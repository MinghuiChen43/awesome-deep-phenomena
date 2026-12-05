#!/usr/bin/env python3
"""Build the website data bundle from README.md.

README.md stays the single source of truth. This script parses every paper entry
and every related resource link, merges duplicates, and writes
``site/data/data.js`` (``window.__ADP__ = {...}``) for the static site in
``site/``.

Usage:
    python3 scripts/build_site.py            # write site/data/data.js
    python3 scripts/build_site.py --check    # also print a report and fail on parser regressions

Standard library only, so it runs anywhere Python 3.9+ is available.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
OUT = ROOT / "site" / "data" / "data.js"
REPO_URL = "https://github.com/MinghuiChen43/awesome-deep-phenomena"

# Order matters: it is the display order and the fixed color-slot order on the site.
TOPICS = [
    {
        "slug": "empirical",
        "name": "Empirical Study",
        "short": "Empirical",
        "blurb": "Broad empirical studies of generalization, memorization, representation geometry, scaling, fine-tuning, and optimization dynamics.",
    },
    {
        "slug": "collapse",
        "name": "Neural Collapse",
        "short": "Neural Collapse",
        "blurb": "Terminal-phase training geometry, simplex ETF class means, classifier alignment, and representation collapse.",
    },
    {
        "slug": "double-descent",
        "name": "Deep Double Descent",
        "short": "Double Descent",
        "blurb": "Double descent curves, benign overfitting, interpolation thresholds, and bias-variance trade-offs under overparameterization.",
    },
    {
        "slug": "lottery-ticket",
        "name": "Lottery Ticket Hypothesis",
        "short": "Lottery Ticket",
        "blurb": "Sparse trainable subnetworks, pruning at initialization, weight rewinding, and strong lottery tickets.",
    },
    {
        "slug": "emergence",
        "name": "Emergence and Phase Transitions",
        "short": "Emergence",
        "blurb": "Emergent abilities, grokking, in-context learning transitions, scaling-law crossovers, and sharp phase changes.",
    },
    {
        "slug": "neuroscience",
        "name": "Interactions with Neuroscience",
        "short": "Neuroscience",
        "blurb": "Brain alignment, neural representations, visual psychophysics, cognitive models, and biologically inspired learning.",
    },
    {
        "slug": "bottleneck",
        "name": "Information Bottleneck",
        "short": "Info Bottleneck",
        "blurb": "Information bottleneck dynamics, mutual information, representation compression, and information-theoretic generalization.",
    },
    {
        "slug": "ntk",
        "name": "Neural Tangent Kernel",
        "short": "NTK",
        "blurb": "Infinite-width limits, kernel regimes, lazy versus feature learning, tensor programs, and Gaussian-process limits.",
    },
    {
        "slug": "others",
        "name": "Others",
        "short": "Others",
        "blurb": "Optimization theory, mean-field dynamics, implicit regularization, loss-landscape geometry, expressivity, and generalization bounds.",
    },
]
TOPIC_BY_NAME = {t["name"].lower(): t["slug"] for t in TOPICS}

RESOURCE_GROUPS = [
    ("Related Awesome Lists", "lists", "Awesome Lists"),
    ("Blogs", "blogs", "Blogs"),
    ("Toolboxes", "toolboxes", "Toolboxes"),
    ("Workshops", "workshops", "Workshops"),
    ("Seminar", "seminars", "Seminars"),
    ("Tutorials", "tutorials", "Tutorials"),
    ("Talks", "talks", "Talks"),
    ("Other Resources", "other", "Other"),
]
RESOURCE_GROUP_BY_HEADING = {h.lower(): (slug, label) for h, slug, label in RESOURCE_GROUPS}
RESOURCE_GROUP_BY_SLUG = {slug: (slug, label) for _, slug, label in RESOURCE_GROUPS}
SUBGROUP_SUFFIX = re.compile(r"\s+(lists|toolboxes|workshops|tutorials|talks|blogs)$", re.I)

# Known pre-existing README entries that omit a paper URL (warn in --check, fail on regressions above this).
KNOWN_MISSING_URL_BASELINE = 3

# --- regexes -------------------------------------------------------------------

# Empty link placeholders such as [[paper]]()
EMPTY_LINK = re.compile(r"\s*\[\[?[^\[\]]+\]?\]\(\s*\)")
# [[label]](url)  and  [[label](url)]  and  ([label](url))
LINK_DOUBLE = re.compile(r"\[\[([^\[\]]+)\]\]\((\S+?)\)")
LINK_INNER = re.compile(r"\[\[([^\[\]]+)\]\((\S+?)\)\]")
LINK_SINGLE = re.compile(r"\(?\[([^\[\]]+)\]\((\S+?)\)\)?")
TITLE_END = re.compile(r"\s*\(?\[\[?[^\[\]]+\]")
KEYWORD_LINE = re.compile(r"^(?:key\s*w(?:or|ro)[dk]s?|ke\s*words?|kew\s*words?|keywords?)\s*:\s*(.*)$", re.I)
DIGEST_LINE = re.compile(r"^<details>\s*<summary>\s*Digest\s*</summary>\s*(.*)$", re.I)
AUTHOR_LIST_LINE = re.compile(r"^<details>\s*<summary>\s*Author List\s*</summary>\s*(.*)$", re.I)
TRAILING_VENUE = re.compile(r"\*([^*]+?)\*\s*\.?\s*$")
ARXIV_ID = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
BIORXIV_DATE = re.compile(r"biorxiv\.org/content/10\.1101/(\d{4})\.(\d{2})\.", re.I)
YEAR_SECTION = re.compile(r"^###\s+(?:.+?:\s*)?(\d{4})\b")
YEAR_SUMMARY = re.compile(r"^<summary>\s*(.+?):\s*(\d{4})(\s+and\s+before)?\s*</summary>", re.I)
VENUE_LABEL = re.compile(r"^[A-Za-z][\w&.\- ]*\b(19|20)\d{2}\b")
GITHUB_REPO = re.compile(r"^https?://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?(?:[#?].*)?$")
MD_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")

# Proceedings and journal URLs that encode the venue and year; used only when the
# entry has no arXiv ID (for the year) or no explicit venue (for the venue label).
URL_VENUES = [
    (re.compile(r"(?:papers\.nips\.cc|proceedings\.neurips\.cc)/paper(?:_files/paper)?/(20\d{2})/"), "NeurIPS"),
    (re.compile(r"aclanthology\.org/(20\d{2})\.(emnlp|acl|naacl|eacl|findings|coling)", re.I), None),
    (re.compile(r"openaccess\.thecvf\.com/content(?:_|/)(CVPR|ICCV|WACV|ECCV)_?(20\d{2})", re.I), None),
    (re.compile(r"nature\.com/articles/s42256-0(\d{2})-"), "Nature Machine Intelligence"),
    (re.compile(r"nature\.com/articles/s41586-0(\d{2})-"), "Nature"),
    (re.compile(r"nature\.com/articles/s41583-0(\d{2})-"), "Nature Reviews Neuroscience"),
    (re.compile(r"nature\.com/articles/s41593-0(\d{2})-"), "Nature Neuroscience"),
    (re.compile(r"nature\.com/articles/s41467-0(\d{2})-"), "Nature Communications"),
    (re.compile(r"springer\.com/article/10\.1007/s11263-0(\d{2})-"), "IJCV"),
]

VENUE_ALIASES = {
    "nips": "NeurIPS",
    "neurips": "NeurIPS",
    "usenix": "USENIX Security",
    "usenix security": "USENIX Security",
    "ieee s&p": "S&P",
    "s&p": "S&P",
    "oakland": "S&P",
}


# --- helpers -------------------------------------------------------------------


def fold(text: str) -> str:
    """Lowercase and strip diacritics, for keys and comparisons."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text.lower()


def norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def strip_md_emphasis(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", text).replace("**", "")


def title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", fold(title))


def slugify(text: str, limit: int = 64) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", fold(text)).strip("-")
    return slug[:limit].rstrip("-") or "paper"


def split_venue(venue: str) -> tuple[str, int | None]:
    """'NeurIPS 2019' -> ('NeurIPS', 2019); 'Nature Neuroscience' -> (..., None)."""
    venue = norm_space(venue.strip(" .,*"))
    m = re.search(r"\b((?:19|20)\d{2})\b", venue)
    year = int(m.group(1)) if m else None
    name = norm_space(re.sub(r"\b(?:19|20)\d{2}\b.*$", "", venue)).strip(" ,-(") or venue
    name = re.sub(r"\s*\(.*$", "", name).strip() or name
    name = VENUE_ALIASES.get(name.lower(), name)
    return name, year


def venue_from_url(url: str) -> tuple[str, int | None]:
    """Best-effort (venue, year) from well-known proceedings and journal URL patterns."""
    for pattern, venue in URL_VENUES:
        m = pattern.search(url or "")
        if not m:
            continue
        groups = m.groups()
        if venue == "NeurIPS":
            return venue, int(groups[0])
        if venue is None and groups[0].isdigit():  # ACL Anthology: 2025.emnlp
            name = groups[1].upper() if groups[1].lower() != "findings" else "Findings of ACL"
            return name, int(groups[0])
        if venue is None:  # CVF open access: CVPR2023
            return groups[0].upper(), int(groups[1])
        return venue, 2000 + int(groups[0])
    return "", None


def classify_link(label: str) -> str:
    low = label.strip().lower()
    if low in {"paper", "pdf", "arxiv"}:
        return "paper"
    if low in {"code", "github"}:
        return "code"
    if low in {"dataset", "data", "benchmark"}:
        return "dataset"
    if VENUE_LABEL.match(label.strip()):
        return "venue"
    return "extra"


def format_extra_label(label: str) -> str:
    label = norm_space(label)
    if label.islower():
        return label.capitalize()
    return label


def split_authors(line: str) -> list[str]:
    line = norm_space(line).rstrip(" .")
    if not line:
        return []
    parts = re.split(r",\s*|;\s*|\s+and\s+|\s*&\s*", line)
    return [p.strip(" .") for p in parts if p.strip(" .")]


def split_keywords(raw: str) -> list[str]:
    raw = norm_space(raw.replace("</details>", ""))
    if not raw:
        return []
    parts = raw.split(";") if ";" in raw else (raw.split(",") if raw.count(",") >= 1 and len(raw) < 160 else [raw])
    out = []
    for part in parts:
        kw = part.strip().rstrip(".").strip()
        if not kw or len(kw) > 80:
            continue
        out.append(kw)
    return out


def clean_digest(text: str) -> str:
    text = text.replace("</details>", " ")
    return norm_space(text)


# --- paper parsing -------------------------------------------------------------


class Diagnostics:
    def __init__(self) -> None:
        self.no_authors: list[str] = []
        self.no_keywords: list[str] = []
        self.no_digest: list[str] = []
        self.no_url: list[str] = []
        self.unknown_lines: list[str] = []
        self.unknown_headings: list[str] = []
        self.merged: list[str] = []
        self.year_filled: list[str] = []


def parse_entry(block: list[str], source: str, line_no: int, topic: str, sec_year, sec_before: bool, diag: Diagnostics):
    head = EMPTY_LINK.sub("", block[0][2:].strip()).strip()
    title_match = TITLE_END.search(head)
    title_raw = head[: title_match.start()] if title_match else head
    title = norm_space(strip_md_emphasis(title_raw)).rstrip()
    if title.endswith(".") and not title.endswith(".."):
        title = title[:-1].rstrip()

    links: dict[str, str] = {}
    venue_links: list[tuple[str, str]] = []
    extras: list[dict] = []

    def take(label: str, url: str) -> None:
        url = url.strip()
        if not url:
            return
        kind = classify_link(label)
        if kind == "venue":
            venue_links.append((norm_space(label), url))
        elif kind == "extra":
            extras.append({"label": format_extra_label(label), "url": url})
        elif kind not in links:
            links[kind] = url

    for pattern in (LINK_DOUBLE, LINK_INNER):
        for m in pattern.finditer(head):
            take(m.group(1), m.group(2))
    if not links and not venue_links:
        for m in LINK_SINGLE.finditer(head):
            take(m.group(1), m.group(2))

    authors: list[str] = []
    venue = ""
    keywords: list[str] = []
    digest_parts: list[str] = []
    in_digest = False
    author_seen = False
    orphan_text = ""

    for raw in block[1:]:
        if not raw.strip():
            continue
        line = raw.strip()
        if line.startswith("- "):
            line = line[2:].strip()
            in_digest = False  # a new sub-bullet ends any open digest
        m = DIGEST_LINE.match(line)
        if m:
            in_digest = True
            digest_parts.append(m.group(1))
            continue
        m = AUTHOR_LIST_LINE.match(line)
        if m:
            author_text = m.group(1).replace("</details>", "").strip()
            vm = TRAILING_VENUE.search(author_text)
            if vm:
                venue = vm.group(1)
                author_text = author_text[: vm.start()]
            authors = split_authors(author_text)
            author_seen = True
            continue
        m = KEYWORD_LINE.match(line)
        if m:
            keywords = split_keywords(m.group(1))
            if not keywords and len(m.group(1)) > 80:
                orphan_text = m.group(1)
            continue
        if in_digest:
            digest_parts.append(line)
            continue
        if not author_seen:
            author_seen = True
            vm = TRAILING_VENUE.search(line)
            if vm:
                venue = vm.group(1)
                line = line[: vm.start()]
            authors = split_authors(line)
            continue
        diag.unknown_lines.append(f"{source}:{line_no}: {line[:100]}")

    digest = clean_digest(" ".join(digest_parts)) or clean_digest(orphan_text)

    venue_url = ""
    if not venue and venue_links:
        venue, venue_url = venue_links[0]
    elif venue_links:
        venue_url = venue_links[0][1]
    url_venue, url_year = venue_from_url(links.get("paper", "") or venue_url)
    if not venue and url_venue:
        venue = f"{url_venue} {url_year}" if url_year else url_venue
    venue = norm_space(venue)
    venue_name, venue_year = split_venue(venue) if venue else ("", None)

    arxiv = ""
    for url in [links.get("paper", "")] + [u for _, u in venue_links] + [e["url"] for e in extras]:
        am = ARXIV_ID.search(url or "")
        if am:
            arxiv = am.group(1)
            break
    if arxiv and "paper" in links and ARXIV_ID.search(links["paper"]):
        links["paper"] = f"https://arxiv.org/abs/{arxiv}"
    if "paper" not in links:
        if venue_url:
            links["paper"] = venue_url
        elif extras:
            links["paper"] = extras[0]["url"]
    if venue_url:
        links["venue"] = venue_url

    biorxiv_m = BIORXIV_DATE.search(links.get("paper", ""))
    year = month = None
    approx = False
    if arxiv:
        year = 2000 + int(arxiv[:2])
        month = int(arxiv[2:4])
    elif biorxiv_m:
        year = int(biorxiv_m.group(1))
        month = int(biorxiv_m.group(2))
    elif sec_year and not sec_before:
        year = sec_year
    elif url_year:
        year = url_year
    elif venue_year:
        year = venue_year
    elif sec_year:
        year = sec_year
        approx = True

    label = f"{source}:{line_no} {title[:70]}"
    if not authors:
        diag.no_authors.append(label)
    if not keywords:
        diag.no_keywords.append(label)
    if not digest:
        diag.no_digest.append(label)
    if not links.get("paper"):
        diag.no_url.append(label)

    return {
        "title": title,
        "authors": authors,
        "topic": topic,
        "venue": venue,
        "venueName": venue_name,
        "year": year,
        "month": month,
        "approx": approx,
        "links": links,
        "extras": extras,
        "keywords": keywords,
        "digest": digest,
        "arxiv": arxiv,
        "src": [source],
        "recent": False,
        "_line": line_no,
    }


def parse_papers(lines: list[str], start: int, end: int, source: str, diag: Diagnostics) -> list[dict]:
    """Parse paper entries in lines[start:end]."""
    papers: list[dict] = []
    topic = None
    sec_year = None
    sec_before = False
    section_entries: list[dict] = []

    def close_section() -> None:
        fill_missing_years(section_entries, diag)
        section_entries.clear()

    i = start
    while i < end:
        line = lines[i]
        if line.startswith("## "):
            close_section()
            name = line[3:].strip()
            topic = TOPIC_BY_NAME.get(name.lower())
            if topic is None and name.lower() != "table of contents":
                diag.unknown_headings.append(f"{source}:{i + 1}: {name}")
            sec_year, sec_before = None, False
            i += 1
            continue
        m = YEAR_SECTION.match(line)
        if m:
            sec_year, sec_before = int(m.group(1)), False
            i += 1
            continue
        m = YEAR_SUMMARY.match(line)
        if m:
            sec_year, sec_before = int(m.group(2)), bool(m.group(3))
            i += 1
            continue
        if line.startswith("- ") and topic:
            block = [line]
            j = i + 1
            while j < end:
                nxt = lines[j]
                if nxt.startswith("- ") or nxt.startswith("#") or nxt.startswith("![") or re.match(r"^\s*</?details>\s*$", nxt):
                    break
                if nxt.startswith("<") and not nxt.startswith("<details><summary>Digest"):
                    break
                if nxt.strip() and not nxt[0].isspace():
                    break
                block.append(nxt)
                j += 1
            entry = parse_entry(block, source, i + 1, topic, sec_year, sec_before, diag)
            papers.append(entry)
            section_entries.append(entry)
            i = j
            continue
        i += 1
    close_section()
    return papers


def fill_missing_years(entries: list[dict], diag: Diagnostics) -> None:
    """Entries are ordered newest-first inside a section; borrow a neighbour's year."""
    for idx, entry in enumerate(entries):
        if entry["year"] is not None:
            continue
        neighbour = None
        for k in list(range(idx - 1, -1, -1)) + list(range(idx + 1, len(entries))):
            if entries[k]["year"] is not None and not entries[k]["approx"]:
                neighbour = entries[k]
                break
        if neighbour:
            entry["year"] = neighbour["year"]
            entry["approx"] = True
            diag.year_filled.append(f"{entry['src'][0]}:{entry['_line']} {entry['title'][:60]} -> {entry['year']}")


def merge_papers(entries: list[dict], diag: Diagnostics) -> list[dict]:
    by_key: dict[str, dict] = {}
    ordered: list[dict] = []
    for paper in entries:
        key = paper["arxiv"] or "t:" + title_key(paper["title"])
        if key in by_key:
            kept = by_key[key]
            for kind, url in paper["links"].items():
                kept["links"].setdefault(kind, url)
            seen = {fold(k) for k in kept["keywords"]}
            kept["keywords"] += [k for k in paper["keywords"] if fold(k) not in seen]
            for field in ("authors", "digest", "venue", "venueName"):
                if not kept[field] and paper[field]:
                    kept[field] = paper[field]
            for s in paper["src"]:
                if s not in kept["src"]:
                    kept["src"].append(s)
            diag.merged.append(f"{kept['title'][:70]} ({kept['topic']} + {paper['topic']})")
            continue
        by_key[key] = paper
        ordered.append(paper)
    return ordered


def keyword_key(kw: str) -> str:
    """Case-, spacing-, hyphen- and simple-plural-insensitive key ('Laws' == 'law')."""
    words = re.sub(r"[^a-z0-9]+", " ", fold(kw)).split()
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words)


def canonicalize_keywords(papers: list[dict]) -> None:
    """Unify case/spacing/plural variants of the same keyword to its most common spelling."""
    spellings: dict[str, Counter] = defaultdict(Counter)
    for p in papers:
        for kw in p["keywords"]:
            spellings[keyword_key(kw)][kw] += 1

    def best(counter: Counter) -> str:
        # Most common; prefer a Title-Cased spelling on ties.
        return sorted(counter.items(), key=lambda kv: (-kv[1], not kv[0][:1].isupper(), kv[0]))[0][0]

    canon = {k: best(c) for k, c in spellings.items()}
    for p in papers:
        out, seen = [], set()
        for kw in p["keywords"]:
            key = keyword_key(kw)
            if key in seen:
                continue
            seen.add(key)
            out.append(canon[key])
        p["keywords"] = out


def assign_ids(papers: list[dict]) -> None:
    used: Counter = Counter()
    for p in papers:
        base = p["arxiv"] or slugify(p["title"])
        used[base] += 1
        p["id"] = base if used[base] == 1 else f"{base}-{used[base]}"


# --- resources -----------------------------------------------------------------


def infer_resource_group(name: str, url: str, repo: str) -> str:
    low = f"{name} {url}".lower()
    if repo or any(tok in low for tok in ("awesome", "paper list", "papers")):
        return "lists"
    if "blog" in low or any(host in low for host in ("offconvex.org", "francisbach.com", "hunch.net", "distill.pub")):
        return "blogs"
    if "workshop" in low:
        return "workshops"
    if "tutorial" in low:
        return "tutorials"
    if "seminar" in low:
        return "seminars"
    if "talk" in low or "youtube.com" in low or "bilibili.com" in low:
        return "talks"
    if "toolbox" in low or "library" in low or "benchmark" in low:
        return "toolboxes"
    return "other"


def parse_resources(lines: list[str], start: int, end: int) -> list[dict]:
    items: list[dict] = []
    explicit_group = None
    subgroup = "General"
    current = None
    for line in lines[start:end]:
        if line.startswith("# "):
            explicit_group = RESOURCE_GROUP_BY_HEADING.get(line[2:].strip().lower())
            subgroup = "General"
            current = None
            continue
        if line.startswith("## "):
            heading = line[3:].strip()
            if heading.lower() == "related resources":
                explicit_group = None
                subgroup = "General"
            elif heading.lower() in RESOURCE_GROUP_BY_HEADING:
                explicit_group = RESOURCE_GROUP_BY_HEADING[heading.lower()]
                subgroup = "General"
            else:
                subgroup = SUBGROUP_SUFFIX.sub("", heading) or "General"
            current = None
            continue
        if line.startswith("### "):
            heading = line[4:].strip()
            if heading.lower() in RESOURCE_GROUP_BY_HEADING:
                explicit_group = RESOURCE_GROUP_BY_HEADING[heading.lower()]
                subgroup = "General"
            else:
                subgroup = SUBGROUP_SUFFIX.sub("", heading) or "General"
            current = None
            continue
        m = re.match(r"^- \[([^\]]+)\]\(([^)\s]+)\)(.*)$", line)
        if m:
            name, url, rest = m.group(1), m.group(2), m.group(3)
            repo = ""
            gm = GITHUB_REPO.match(url)
            if gm:
                repo = f"{gm.group(1)}/{gm.group(2)}"
            else:
                bm = re.search(r"img\.shields\.io/github/stars/([\w.-]+/[\w.-]+)", rest)
                if bm:
                    repo = bm.group(1)
            group_slug = explicit_group[0] if explicit_group else infer_resource_group(name, url, repo)
            current = {
                "group": group_slug,
                "subgroup": subgroup,
                "name": norm_space(name),
                "url": url,
                "description": "",
                "repo": repo,
            }
            items.append(current)
            continue
        if current and line.startswith("  ") and line.strip().startswith("- "):
            desc = norm_space(line.strip()[2:])
            desc = MD_LINK.sub(r"\1", desc)
            current["description"] = norm_space(f"{current['description']} {desc}")
    return items


# --- build info ----------------------------------------------------------------


def git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    return {"sha": run("rev-parse", "--short", "HEAD"), "date": run("log", "-1", "--format=%cs")}


# --- main ----------------------------------------------------------------------


def find_line(lines: list[str], predicate, start: int = 0) -> int:
    for idx in range(start, len(lines)):
        if predicate(lines[idx]):
            return idx
    raise SystemExit("Could not find an expected heading; has the README structure changed?")


def build(check: bool) -> int:
    readme_lines = README.read_text(encoding="utf-8").split("\n")
    diag = Diagnostics()

    paper_start = find_line(
        readme_lines,
        lambda l: l.startswith("## ") and l[3:].strip().lower() in TOPIC_BY_NAME,
    )
    res_start = find_line(
        readme_lines,
        lambda l: l.strip().lower() == "## related resources",
        paper_start + 1,
    )
    res_end = find_line(
        readme_lines,
        lambda l: l.strip().lower() == "# contributing",
        res_start + 1,
    )

    raw_papers = parse_papers(readme_lines, paper_start, res_start, "README", diag)
    raw_count = len(raw_papers)
    papers = merge_papers(raw_papers, diag)
    canonicalize_keywords(papers)

    # Newest first, as in README.md: year, month, then arXiv ID descending.
    papers.sort(
        key=lambda p: (
            -(p["year"] or 0),
            -(p["month"] or 0),
            -(float(p["arxiv"]) if p["arxiv"] else 0.0),
            fold(p["title"]),
        )
    )
    assign_ids(papers)

    years = [p["year"] for p in papers if p["year"]]
    max_year = max(years) if years else 0
    recent_from = max_year - 1 if max_year else 0
    for p in papers:
        p["recent"] = bool(p["year"] and p["year"] >= recent_from)

    resources = parse_resources(readme_lines, res_start, res_end)

    # Aggregates for the filters and topic descriptions.
    topic_counts = Counter(p["topic"] for p in papers)
    year_counts = Counter(p["year"] for p in papers if p["year"])
    venue_counts = Counter(p["venueName"] for p in papers if p["venueName"])
    kw_by_topic = {}
    for t in TOPICS:
        c = Counter(kw for p in papers if p["topic"] == t["slug"] for kw in p["keywords"])
        kw_by_topic[t["slug"]] = [k for k, _ in c.most_common(14)]

    for p in papers:
        p.pop("_line", None)
        p.pop("approx")
        if not p["extras"]:
            p.pop("extras")
        if not p["recent"]:
            p.pop("recent")

    info = git_info()
    data = {
        "meta": {
            "repo": REPO_URL,
            "commit": info["sha"],
            "updated": info["date"],
            "recentFrom": recent_from,
        },
        "topics": TOPICS,
        "resourceGroups": [{"slug": s, "label": label} for _, s, label in RESOURCE_GROUPS],
        "stats": {
            "topicCounts": dict(topic_counts),
            "venues": [[v, n] for v, n in venue_counts.most_common(24)],
            "keywordsByTopic": kw_by_topic,
        },
        "papers": papers,
        "resources": resources,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    OUT.write_text(
        "/* Generated by scripts/build_site.py from README.md. Do not edit. */\n"
        f"window.__ADP__={payload};\n",
        encoding="utf-8",
    )

    print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KiB)")
    print(f"Papers: {len(papers)} unique ({raw_count} parsed, {len(diag.merged)} duplicates merged); resources: {len(resources)}")

    if not check:
        return 0

    print("\nBy topic:")
    for t in TOPICS:
        print(f"  {t['name']:<38} {topic_counts.get(t['slug'], 0):>5}")
    print("\nBy year:")
    print("  " + "  ".join(f"{y}:{n}" for y, n in sorted(year_counts.items())))
    print(f"\nTop venues: {', '.join(f'{v} ({n})' for v, n in venue_counts.most_common(10))}")
    print("\nResources by group:")
    for _, slug, label in RESOURCE_GROUPS:
        cnt = sum(1 for r in resources if r["group"] == slug)
        if cnt:
            print(f"  {label:<14} {cnt:>4}")

    def show(name: str, items: list[str], limit: int = 12) -> None:
        print(f"\n{name}: {len(items)}")
        for item in items[:limit]:
            print(f"  - {item}")
        if len(items) > limit:
            print(f"  ... and {len(items) - limit} more")

    show("Merged duplicates", diag.merged)
    show("Missing authors", diag.no_authors)
    show("Missing keywords", diag.no_keywords)
    show("Missing digest", diag.no_digest)
    show("Missing URL (known baseline <= 3)", diag.no_url)
    show("Years borrowed from neighbours", diag.year_filled)
    show("Unrecognised lines", diag.unknown_lines)
    show("Unknown headings", diag.unknown_headings)

    failures = []
    if len(papers) < 500:
        failures.append(f"only {len(papers)} papers parsed (expected >= 500)")
    if len(resources) < 5:
        failures.append(f"only {len(resources)} resources parsed (expected >= 5)")
    if len(diag.no_url) > KNOWN_MISSING_URL_BASELINE:
        failures.append(f"{len(diag.no_url)} papers without a URL (baseline {KNOWN_MISSING_URL_BASELINE}): {diag.no_url[:5]}")
    missing_titles = [p["id"] for p in papers if not p["title"]]
    if missing_titles:
        failures.append(f"{len(missing_titles)} papers without a title")
    missing_years = [p["title"][:60] for p in papers if not p["year"]]
    if missing_years:
        failures.append(f"{len(missing_years)} papers without a year: {missing_years[:5]}")
    if diag.unknown_lines:
        failures.append(f"{len(diag.unknown_lines)} unrecognised lines: {diag.unknown_lines[:5]}")
    if diag.unknown_headings:
        failures.append("unknown paper headings (add them to TOPICS)")

    if failures:
        print("\nCHECK FAILED:")
        for f in failures:
            print(f"  ✗ {f}")
        return 1
    print("\nCHECK PASSED")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="print a parse report and exit non-zero on regressions")
    args = parser.parse_args()
    sys.exit(build(args.check))


if __name__ == "__main__":
    main()
