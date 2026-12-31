# Licensing

Three different things live here, under three different sets of terms. This is a summary, not legal advice.

| What | Terms |
|---|---|
| Code, configs, docs, templates | MIT ([LICENSE](../LICENSE)). Skill files marked `license: Apache-2.0` keep that license |
| The song, the characters (Minemi, Hugo, Dani) and the images in `projects/una-peticion-especial` and `docs/media` | All rights reserved. Included so you can study and re-run the example. Use your own song and characters for your own videos |
| Model weights | Not distributed here. You download them from their publishers, under their licenses |

## Read this before using MiniMax H3

H3 is the default engine because it gave the best results in our tests. Its weights are public, but they are **not** under an open-source license.

The [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) (text dated 2 August 2026) excludes the
**European Union, the United Kingdom, South Korea and the United States**. The restriction covers using the model *and* using, distributing
or displaying its outputs in those territories. It also has an acceptable use policy, a revenue threshold and naming rules for commercial products.

- **Outside those territories:** read the license, then enable H3.
- **Inside them:** ask MiniMax for a license with their [request form](https://platform.minimax.io/h3-license), or use Wan or LTX.
- **Our example does not cover you.** The film was made under an authorization given to its author. It does not transfer to anyone who clones this repository.

That is why H3 ships locked. To enable it, set this in `configs/studio.yaml`:

```yaml
video:
  default_engine: h3
  allow_restricted_models: true
```

To stay on permissive models, set `default_engine: wan` and leave the lock on. Every H3 output gets a `restricted` tag in its JSON sidecar, so you can trace it later.

## The other models

| Model | Role | License |
|---|---|---|
| Qwen-Image-Edit-2511 | start images | Apache-2.0 |
| Wan 2.2, InfiniteTalk, Wan-Animate-2 | video, lip-sync, motion transfer | Apache-2.0 |
| LTX-2.3 | video with audio | LTX-2 community license |
| Real-ESRGAN animevideov3 | upscaling | BSD-3-Clause |
| SeedVR2 | upscaling, realistic footage | Apache-2.0 |
| RIFE / FILM | interpolation | MIT / Apache-2.0 |

`configs/models.yaml` lists the source and license of every file. Check the current terms yourself: they change.

If you use Suno for the song, its terms and your plan decide what you can do with the audio.
