"""Text -> music generation with identical decoding settings for every model.

* Temperature + nucleus (top-p) sampling.
* Grammar masks so every representation only produces well-formed sequences
  (CP-REMI+: BOS -> TEMPO -> BAR -> ...; note positions never move backwards inside a bar;
  REMI-flat: Position -> Track -> Pitch -> Duration -> Velocity; MIDI-like: note-offs only for
  sounding notes), a maximum number of bars and a notes-per-bar guard.
* Classifier-free guidance: logits = uncond + w * (cond - uncond), for models trained with prompt
  dropout (w = 1 disables it).
* Best-of-N: N candidates in one batch, picked by the reranker (or the first one if rerank=False).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.attributes import Thresholds
from src.data.midi_io import Note, write_midi
from src.data.tokenizers import (
    DURATION_BINS, N_PITCHES, N_TRACKS, N_VELOCITY_BINS, STEPS_PER_BAR, TEMPO_BINS, CPREMITokenizer, get_tokenizer,
)
from src.evaluation.metrics import song_from_notes
from src.inference.reranker import score_candidate
from src.models.text_encoders import ATTRIBUTE_CLASSES, TextEncoding
from src.models.text_to_music import TextToMusic, load_compact_state_dict


@dataclass
class GenerationConfig:
    max_bars: int = 16
    max_tokens: int = 2048
    temperature: float = 1.0
    top_p: float = 0.95
    cfg_scale: float = 2.0           # 1.0 = no guidance; ignored for models trained without prompt dropout
    best_of_n: int = 4
    rerank: bool = True
    rerank_with_labels: bool = False  # True only when the user supplies attributes (never for fair evaluation)
    max_notes_per_bar: int = 48
    seed: int = 0


@dataclass
class Candidate:
    notes: list[Note]
    tempo_bpm: float
    n_bars: int
    tokens: np.ndarray
    scores: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------- sampling

def sample(logits: torch.Tensor, allowed: torch.Tensor, temperature: float, top_p: float,
           gen: torch.Generator) -> torch.Tensor:
    """logits (B, V), allowed (B, V) bool -> sampled ids (B,). Rows with nothing allowed return 0."""
    logits = logits.float().masked_fill(~allowed, float("-inf"))
    empty = ~allowed.any(-1)
    logits[empty, 0] = 0.0
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        drop = (torch.cumsum(probs, dim=-1) - probs) > top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=gen).squeeze(-1)


def _guide(cond: torch.Tensor, uncond: torch.Tensor | None, w: float) -> torch.Tensor:
    return cond if uncond is None else uncond + w * (cond - uncond)


# --------------------------------------------------------------------------- generator

class Generator:
    def __init__(self, model: TextToMusic, thresholds: Thresholds | None = None, device: str | None = None) -> None:
        self.model = model.eval()
        self.device = device or next(model.parameters()).device.type
        self.thresholds = thresholds or Thresholds()
        self.rep = model.representation
        self.tok = get_tokenizer(self.rep)

    # ------------------------------------------------------------------ text
    def _encode(self, prompt: str, mentioned: dict | None, n: int) -> TextEncoding:
        attr = None
        if self.model.uses_attributes or mentioned is not None:
            attr = {k: torch.full((n,), -1, dtype=torch.long, device=self.device) for k in ATTRIBUTE_CLASSES}
            for k, v in (mentioned or {}).items():
                if k in attr and v is not None:
                    attr[k][:] = _class_id(k, v)
        return self.model.encode_text([prompt] * n, attr)

    @torch.no_grad()
    def generate(self, prompt: str, mentioned: dict | None = None, config: GenerationConfig | None = None) -> dict[str, Any]:
        """Generate ``best_of_n`` candidates for one prompt and return the chosen one plus all scores.

        ``mentioned`` (attribute -> label) is used by attribute-only models (M4-A) and the reranker.
        """
        cfg = config or GenerationConfig()
        n = max(1, cfg.best_of_n)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(cfg.seed)
        text = self._encode(prompt, mentioned, n)
        use_cfg = cfg.cfg_scale != 1.0 and self.model.cfg_dropout > 0
        null = self.model.null_text(n) if use_cfg else None
        if self.model.is_compound:
            seqs, bars = self._generate_cp(text, null, cfg, gen, n)
        else:
            seqs, bars = self._generate_flat(text, null, cfg, gen, n)

        cands = []
        for seq, nb in zip(seqs, bars):
            notes, tempo = self.tok.decode(seq)
            song = song_from_notes(notes, tempo, nb)
            c = Candidate(notes, tempo, song.n_bars, seq)
            c.scores = score_candidate(song, mentioned or {}, self.thresholds, cfg.rerank_with_labels)
            cands.append(c)
        best = max(range(n), key=lambda i: cands[i].scores["score"]) if cfg.rerank else 0
        return {"best": cands[best], "best_index": best, "candidates": cands, "config": asdict(cfg),
                "prompt": prompt, "mentioned": mentioned or {}}

    # ------------------------------------------------------------------ CP-REMI+
    def _generate_cp(self, text, null, cfg: GenerationConfig, gen, n):
        T = CPREMITokenizer
        m, dev = self.model, self.device
        sizes = m.vocab_sizes
        st_c = m.init_state(text)
        st_u = m.init_state(null) if null is not None else None
        row = torch.zeros(n, 1, 6, dtype=torch.long, device=dev)
        row[:, 0, 0] = T.BOS
        rows = [row[:, 0].clone()]
        bars = [0] * n
        notes_in_bar = [0] * n
        last_pos = [0] * n
        phase = ["start"] * n            # start -> tempo done -> in bars
        done = [False] * n

        for _ in range(cfg.max_tokens):
            h_c, st_c = m.step(row, text, st_c)
            h_u = None
            if st_u is not None:
                h_u, st_u = m.step(row, null, st_u)
            hc = h_c[:, -1]
            hu = h_u[:, -1] if h_u is not None else None

            fam_allowed = torch.zeros(n, sizes[0], dtype=torch.bool, device=dev)
            for i in range(n):
                if done[i]:
                    fam_allowed[i, T.EOS] = True
                elif phase[i] == "start":
                    fam_allowed[i, T.TEMPO] = True
                elif phase[i] == "tempo":
                    fam_allowed[i, T.BAR] = True
                else:
                    fam_allowed[i, T.EOS] = True
                    fam_allowed[i, T.BAR] = bars[i] < cfg.max_bars
                    fam_allowed[i, T.NOTE] = notes_in_bar[i] < cfg.max_notes_per_bar
            fam_logits = _guide(m.head.family_logits(hc), m.head.family_logits(hu) if hu is not None else None, cfg.cfg_scale)
            fam = sample(fam_logits, fam_allowed, cfg.temperature, cfg.top_p, gen)

            slot_c = m.head.slot_logits(hc, fam)
            slot_u = m.head.slot_logits(hu, fam) if hu is not None else None
            new = torch.zeros(n, 6, dtype=torch.long, device=dev)
            new[:, 0] = fam
            for s in range(1, 6):
                allowed = torch.zeros(n, sizes[s], dtype=torch.bool, device=dev)
                for i in range(n):
                    f = int(fam[i])
                    if f == T.TEMPO and s == 1:
                        allowed[i, 1 : len(TEMPO_BINS) + 1] = True
                    elif f == T.NOTE:
                        if s == 1:
                            allowed[i, max(1, last_pos[i]) : STEPS_PER_BAR + 1] = True
                        else:
                            allowed[i, 1 : {2: N_TRACKS, 3: N_PITCHES, 4: len(DURATION_BINS), 5: N_VELOCITY_BINS}[s] + 1] = True
                if not allowed.any():
                    continue
                lg = _guide(slot_c[s - 1], slot_u[s - 1] if slot_u is not None else None, cfg.cfg_scale)
                val = sample(lg, allowed, cfg.temperature, cfg.top_p, gen)
                new[:, s] = torch.where(allowed.any(-1), val, torch.zeros_like(val))

            for i in range(n):
                f = int(new[i, 0])
                if done[i]:
                    continue
                if f == T.TEMPO:
                    phase[i] = "tempo"
                elif f == T.BAR:
                    phase[i], bars[i], notes_in_bar[i], last_pos[i] = "bars", bars[i] + 1, 0, 0
                elif f == T.NOTE:
                    notes_in_bar[i] += 1
                    last_pos[i] = int(new[i, 1])
                elif f == T.EOS:
                    done[i] = True
            rows.append(new)
            row = new[:, None]
            if all(done):
                break
        seq = torch.stack(rows, dim=1).cpu().numpy()
        out = []
        for i in range(n):
            s = seq[i]
            eos = np.flatnonzero(s[:, 0] == T.EOS)
            out.append(s[: eos[0] + 1] if len(eos) else s)
        return out, bars

    # ------------------------------------------------------------------ flat (MIDI-like, REMI-flat)
    def _generate_flat(self, text, null, cfg: GenerationConfig, gen, n):
        m, dev, v = self.model, self.device, self.tok.vocab
        size = m.vocab_sizes[0]
        st_c = m.init_state(text)
        st_u = m.init_state(null) if null is not None else None
        tok = torch.full((n, 1), v.tok("BOS"), dtype=torch.long, device=dev)
        toks = [tok[:, 0].clone()]
        state = [_FlatState() for _ in range(n)]
        for _ in range(cfg.max_tokens):
            h_c, st_c = m.step(tok, text, st_c)
            lg = m.head(h_c[:, -1])[0]
            if st_u is not None:
                h_u, st_u = m.step(tok, null, st_u)
                lg = _guide(lg, m.head(h_u[:, -1])[0], cfg.cfg_scale)
            allowed = torch.zeros(n, size, dtype=torch.bool, device=dev)
            for i in range(n):
                self._flat_allowed(allowed[i], state[i], cfg)
            nxt = sample(lg, allowed, cfg.temperature, cfg.top_p, gen)
            for i in range(n):
                self._flat_update(state[i], int(nxt[i]), cfg)
            toks.append(nxt)
            tok = nxt[:, None]
            if all(s.done for s in state):
                break
        seq = torch.stack(toks, dim=1).cpu().numpy()
        out = []
        eos_id = v.tok("EOS")
        for i in range(n):
            s = seq[i]
            eos = np.flatnonzero(s == eos_id)
            out.append(s[: eos[0] + 1] if len(eos) else s)
        return out, [s.bars for s in state]

    def _range(self, row: torch.Tensor, group: str, lo: int = 0, hi: int | None = None) -> None:
        off, size = self.tok.vocab.offsets[group], self.tok.vocab.sizes[group]
        row[off + lo : off + (size if hi is None else hi)] = True

    def _flat_allowed(self, row: torch.Tensor, s: "_FlatState", cfg: GenerationConfig) -> None:
        if s.done:
            self._range(row, "EOS")
            return
        if s.phase == "start":
            self._range(row, "TEMPO")
            return
        if self.rep == "midi_like":
            self._range(row, "EOS")
            if s.now >= cfg.max_bars * STEPS_PER_BAR:
                return
            self._range(row, "SHIFT")
            self._range(row, "VEL")
            if s.notes_in_bar < cfg.max_notes_per_bar:
                self._range(row, "ON")
            off = self.tok.vocab.offsets["OFF"]
            for tp in s.open_notes:
                row[off + tp] = True
            return
        # REMI-flat grammar
        nxt = s.expect
        if nxt == "after_tempo":
            self._range(row, "BAR")
        elif nxt == "after_bar":
            self._range(row, "EOS")
            if s.bars < cfg.max_bars:
                self._range(row, "BAR")
            if s.notes_in_bar < cfg.max_notes_per_bar:
                self._range(row, "POS")
        elif nxt == "TRACK":
            self._range(row, "TRACK")
        elif nxt == "PITCH":
            self._range(row, "PITCH")
        elif nxt == "DUR":
            self._range(row, "DUR")
        elif nxt == "VEL":
            self._range(row, "VEL")
        elif nxt == "after_note":
            self._range(row, "EOS")
            if s.bars < cfg.max_bars:
                self._range(row, "BAR")
            if s.notes_in_bar < cfg.max_notes_per_bar:
                self._range(row, "TRACK")
                if s.pos + 1 < STEPS_PER_BAR:
                    self._range(row, "POS", s.pos + 1)

    def _flat_update(self, s: "_FlatState", t: int, cfg: GenerationConfig) -> None:
        if s.done:
            return
        name, val = self.tok.vocab.group_of(t)
        if name == "EOS":
            s.done = True
        elif name == "TEMPO":
            s.phase, s.expect = "body", "after_tempo"
        elif self.rep == "midi_like":
            if name == "SHIFT":
                before = s.now // STEPS_PER_BAR
                s.now += val + 1
                if s.now // STEPS_PER_BAR != before:
                    s.notes_in_bar = 0
                s.bars = max(s.bars, (s.now - 1) // STEPS_PER_BAR + 1)
            elif name == "ON":
                s.open_notes.add(val)
                s.notes_in_bar += 1
                s.bars = max(s.bars, s.now // STEPS_PER_BAR + 1)
            elif name == "OFF":
                s.open_notes.discard(val)
        else:
            if name == "BAR":
                s.bars += 1
                s.notes_in_bar, s.pos, s.expect = 0, -1, "after_bar"
            elif name == "POS":
                s.pos, s.expect = val, "TRACK"
            elif name == "TRACK":
                s.expect = "PITCH"
            elif name == "PITCH":
                s.expect = "DUR"
            elif name == "DUR":
                s.expect = "VEL"
            elif name == "VEL":
                s.expect = "after_note"
                s.notes_in_bar += 1


@dataclass
class _FlatState:
    phase: str = "start"
    expect: str = ""
    done: bool = False
    bars: int = 0
    notes_in_bar: int = 0
    pos: int = -1
    now: int = 0
    open_notes: set = field(default_factory=set)


def _class_id(attr: str, value: Any) -> int:
    from src.data.attributes import (
        DENSITY_CLASSES, DYNAMICS_CLASSES, MODE_CLASSES, MOOD_CLASSES, REGISTER_CLASSES, TEMPO_CLASSES,
    )

    if attr == "key":
        return int(value)
    table = {"tempo": TEMPO_CLASSES, "mode": MODE_CLASSES, "density": DENSITY_CLASSES,
             "dynamics": DYNAMICS_CLASSES, "register": REGISTER_CLASSES, "mood": MOOD_CLASSES}[attr]
    return table.index(value)


# --------------------------------------------------------------------------- loading / saving

def load_model(checkpoint: str | Path, device: str = "cpu") -> tuple[TextToMusic, Thresholds, dict]:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = TextToMusic(cfg["model"])
    load_compact_state_dict(model, ck["model"])
    model.to(device).eval()
    th = Thresholds.from_dict(ck["thresholds"]) if "thresholds" in ck else Thresholds()
    return model, th, cfg


def save_candidate(c: Candidate, path: str | Path) -> Path:
    return write_midi(c.notes, c.tempo_bpm, path)


def render_wav(midi_path: str | Path, wav_path: str | Path, soundfont: str | Path,
               sample_rate: int = 44100) -> Path:
    """Render MIDI to WAV with the fluidsynth command-line tool (available on Colab via apt)."""
    import shutil
    import subprocess

    if shutil.which("fluidsynth") is None:
        raise RuntimeError("fluidsynth not found (Colab: !apt-get install -y fluidsynth fluid-soundfont-gm)")
    subprocess.run(["fluidsynth", "-ni", "-F", str(wav_path), "-r", str(sample_rate), str(soundfont), str(midi_path)],
                   check=True, capture_output=True)
    return Path(wav_path)
