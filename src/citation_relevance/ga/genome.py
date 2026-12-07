"""Chromosome of the genetic algorithm: which relations the HAN reads and how their neighbours are chosen.

Twelve genes, all small integers:

* five switches, one per relation (``references``, ``cited_by``, ``pap``, ``psp``, ``ptp``); at least one is on;
* four neighbour counts (index in ``counts``): the citing papers sampled at the first hop (``cited_by``) and the
  neighbours kept per paper for ``pap``, ``psp``, ``ptp``;
* two modes (index in ``modes``) for ``psp`` and ``ptp``: neighbours drawn at random or nearest by embedding;
* one switch for the self-loops: with it, a paper is its own neighbour in every relation the model reads (Wang et
  al., 2019, definition 3.3). It is never silent.

The outgoing references have no count: they are all kept (rule of the mini-batches).

The genes of a relation that is off are silent. A **configuration** is the canonical form of a genome, where they
are dropped: two genomes with the same configuration are the same model. The cache and every count of evaluations
work on configurations, identified by ``config_key``.

No randomness of its own: every function that draws takes a ``random.Random``-like source.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

RELATIONS = ("references", "cited_by", "pap", "psp", "ptp")
COUNTED = ("cited_by", "pap", "psp", "ptp")
MODED = ("psp", "ptp")
LOOPS = "self_loops"
N_GENES = len(RELATIONS) + len(COUNTED) + len(MODED) + 1
GENE_NAMES = (*[f"{name}_on" for name in RELATIONS], *[f"{name}_count" for name in COUNTED], *[f"{name}_mode" for name in MODED],
              LOOPS)


@dataclass(frozen=True)
class Space:
    """Values of the genes, and the defaults of the model before the search (those of the full HAN)."""

    counts: tuple[int, ...]
    modes: tuple[str, ...]
    default_count: int
    default_citers: int
    default_mode: str

    @classmethod
    def from_config(cls, cfg: dict, loader: dict) -> Space:
        """``cfg``: the ``ga.space`` section; the defaults are read from the loaders (first-hop numbers)."""
        space = cls(tuple(cfg["counts"]), tuple(cfg["modes"]), loader["metapath"][0], loader["citations"][0], cfg["modes"][0])
        if space.default_count not in space.counts or space.default_citers not in space.counts:
            raise ValueError("les nombres de voisins par défaut doivent faire partie des valeurs du chromosome")
        return space

    def sizes(self) -> list[int]:
        """Number of values of every gene."""
        return [2] * len(RELATIONS) + [len(self.counts)] * len(COUNTED) + [len(self.modes)] * len(MODED) + [2]


def decode(genome: list[int], space: Space) -> dict[str, Any]:
    """Configuration of a genome: ``references`` on or off; ``cited_by`` and ``pap``: a number of neighbours or
    None; ``psp`` and ``ptp``: ``[mode, number]`` or None; ``self_loops`` on or off."""
    if len(genome) != N_GENES:
        raise ValueError(f"un génome a {N_GENES} gènes")
    on = dict(zip(RELATIONS, genome[:len(RELATIONS)], strict=True))
    count = {name: space.counts[g] for name, g in zip(COUNTED, genome[len(RELATIONS):len(RELATIONS) + len(COUNTED)], strict=True)}
    mode = {name: space.modes[g] for name, g in zip(MODED, genome[len(RELATIONS) + len(COUNTED):-1], strict=True)}
    if not any(on.values()):
        raise ValueError("aucune relation active")
    return {"references": bool(on["references"]),
            "cited_by": count["cited_by"] if on["cited_by"] else None,
            "pap": count["pap"] if on["pap"] else None,
            **{name: [mode[name], count[name]] if on[name] else None for name in MODED},
            LOOPS: bool(genome[-1])}


def encode(config: dict[str, Any], space: Space) -> list[int]:
    """A genome of a configuration; the silent genes take the default values."""
    on = [int(bool(config[name])) if name == "references" else int(config[name] is not None) for name in RELATIONS]
    number = {"cited_by": config["cited_by"], "pap": config["pap"],
              **{name: config[name][1] if config[name] else None for name in MODED}}
    default = {"cited_by": space.default_citers}
    counts = [space.counts.index(number[name] if number[name] is not None else default.get(name, space.default_count))
              for name in COUNTED]
    modes = [space.modes.index(config[name][0] if config[name] else space.default_mode) for name in MODED]
    return [*on, *counts, *modes, int(config[LOOPS])]


def config_key(config: dict[str, Any]) -> str:
    """Short identifier of a configuration, e.g. ``ref1.cit10.pap0.psp-n5.ptp-r20`` (0: relation off), followed by
    ``.loops`` with self-loops. Without them the key is the one of the evaluations made before the gene existed."""
    parts = [f"ref{int(config['references'])}", f"cit{config['cited_by'] or 0}", f"pap{config['pap'] or 0}"]
    for name in MODED:
        parts.append(f"{name}-{config[name][0][0]}{config[name][1]}" if config[name] else f"{name}0")
    return ".".join(parts + (["loops"] if config[LOOPS] else []))


def active(config: dict[str, Any]) -> tuple[str, ...]:
    """Names of the relations a configuration reads."""
    return tuple(name for name in RELATIONS if config[name])


def default_config(space: Space, relations: tuple[str, ...] = RELATIONS, self_loops: bool = False) -> dict[str, Any]:
    """The configuration reading ``relations`` with the default neighbours (the model before the search)."""
    return {"references": "references" in relations,
            "cited_by": space.default_citers if "cited_by" in relations else None,
            "pap": space.default_count if "pap" in relations else None,
            **{name: [space.default_mode, space.default_count] if name in relations else None for name in MODED},
            LOOPS: bool(self_loops)}


def relation_subsets(space: Space, self_loops: bool = False) -> list[dict[str, Any]]:
    """The 31 non-empty subsets of the five relations, with the default neighbours."""
    subsets = [tuple(name for name, kept in zip(RELATIONS, bits, strict=True) if kept)
               for bits in product((1, 0), repeat=len(RELATIONS)) if any(bits)]
    return [default_config(space, subset, self_loops) for subset in subsets]


def enumerated(space: Space) -> list[dict[str, Any]]:
    """The configurations of the enumeration: the 31 subsets without self-loops, then the same with them."""
    return [config for self_loops in (False, True) for config in relation_subsets(space, self_loops)]


def all_configurations(space: Space) -> dict[str, dict[str, Any]]:
    """Every configuration of the space, by key."""
    out = {}
    for genome in product(*[range(size) for size in space.sizes()]):
        if any(genome[:len(RELATIONS)]):
            config = decode(list(genome), space)
            out[config_key(config)] = config
    return out


# ---------------------------------------------------------------------- drawing and variation
def repair(genome: list[int], rng: Any) -> list[int]:
    """Switch one relation on, drawn at random, when a genome has none."""
    if not any(genome[:len(RELATIONS)]):
        genome[rng.randrange(len(RELATIONS))] = 1
    return genome


def random_genome(rng: Any, space: Space) -> list[int]:
    """Every gene drawn uniformly, then repaired."""
    return repair([rng.randrange(size) for size in space.sizes()], rng)


def mutate(genome: list[int], rng: Any, space: Space, probability: float) -> list[int]:
    """Each gene changes with ``probability`` to another of its values, drawn uniformly; then the genome is repaired."""
    for i, size in enumerate(space.sizes()):
        if rng.random() < probability:
            genome[i] = rng.choice([value for value in range(size) if value != genome[i]])
    return repair(genome, rng)


def draw_distinct(rng: Any, space: Space, n: int, seen: set[str] | None = None) -> list[list[int]]:
    """``n`` random genomes with ``n`` distinct configurations, none of them in ``seen``."""
    taken, out = set(seen or ()), []
    while len(out) < n:
        genome = random_genome(rng, space)
        key = config_key(decode(genome, space))
        if key not in taken:
            taken.add(key)
            out.append(genome)
    return out
