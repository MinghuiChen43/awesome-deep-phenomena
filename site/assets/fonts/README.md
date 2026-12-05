# Fonts

Subset web fonts for the website. Both are licensed under the SIL Open Font License 1.1.

| File | Source | License |
|---|---|---|
| `inter.woff2` | [Inter 4.1](https://github.com/rsms/inter/releases/tag/v4.1), `web/InterVariable.woff2` | `Inter-OFL.txt` |
| `geist-mono.woff2` | [Geist Mono](https://github.com/google/fonts/tree/main/ofl/geistmono), `GeistMono[wght].ttf` | `GeistMono-OFL.txt` |

Inter is self-hosted because the Google Fonts build drops the `cv01` and `ss03` features the site uses.

The subsets keep Latin (including Vietnamese and pinyin), Greek, punctuation, arrows and math symbols, and weights 400-600.
If a new entry needs a character outside that set, the browser falls back to a system font.
To rebuild, download the two source files and run:

```bash
uv run --no-project --with fonttools --with brotli python - InterVariable.woff2 "GeistMono[wght].ttf" site/assets/fonts <<'PY'
import io, sys
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

inter, mono, out = sys.argv[1:]

def reload(font):
    font.flavor = None
    buf = io.BytesIO()
    font.save(buf)
    buf.seek(0)
    return TTFont(buf)

def build(src, dest, weights, ranges, features):
    font = reload(TTFont(src))
    font = reload(instancer.instantiateVariableFont(font, {'wght': weights}))
    options = subset.Options()
    options.layout_features = features
    subsetter = subset.Subsetter(options)
    subsetter.populate(unicodes=[c for a, b in ranges for c in range(a, b + 1)])
    subsetter.subset(font)
    font.flavor = 'woff2'
    font.save(dest)

build(inter, f'{out}/inter.woff2', (400, 600), [
    (0x20, 0x7E), (0xA0, 0x24F), (0x2C6, 0x2DD), (0x300, 0x330), (0x370, 0x3FF), (0x1E00, 0x1EFF),
    (0x2010, 0x2033), (0x2039, 0x203A), (0x20AC, 0x20AC), (0x2113, 0x2122), (0x2190, 0x2199),
    (0x2200, 0x22FF), (0x2318, 0x2318), (0x2713, 0x2713),
], ['kern', 'liga', 'calt', 'ccmp', 'locl', 'mark', 'mkmk', 'tnum', 'case', 'cv01', 'ss03'])

build(mono, f'{out}/geist-mono.woff2', (400, 500), [
    (0x20, 0x7E), (0xA0, 0xA0), (0xB7, 0xB7), (0x2013, 0x2014), (0x2018, 0x2019), (0x201C, 0x201D), (0x2026, 0x2026),
], ['kern', 'ccmp', 'zero'])
PY
```
