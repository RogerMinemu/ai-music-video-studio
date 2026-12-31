"""Fast CPU-only tests for the orchestration layer (no GPU, no ComfyUI needed)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from studio.env import bootstrap_env

bootstrap_env()

from studio.comfy.graph import Graph, save_video  # noqa: E402
from studio.errors import ExecutionError, InputError, OutOfMemory, is_oom  # noqa: E402
from studio.flows import base as flows  # noqa: E402
from studio.jobs import runner  # noqa: E402
from studio.jobs.store import JobStore, cache_key  # noqa: E402


def stage(p):
    return f"studio/{Path(p).name}"


# ------------------------------------------------------------------ graph
def test_graph_refs_and_dotted_inputs():
    g = Graph()
    a = g.node("LoadImage", image="x.png")
    b = g.node("Foo", image=a[0], other=a, none_is_dropped=None, **{"format.codec": "h264"})
    api = g.to_api()
    assert api[b.node_id]["inputs"]["image"] == [a.node_id, 0]
    assert api[b.node_id]["inputs"]["other"] == [a.node_id, 0]
    assert "none_is_dropped" not in api[b.node_id]["inputs"]
    assert api[b.node_id]["inputs"]["format.codec"] == "h264"
    assert g.sha256() == g.sha256()


def test_save_video_uses_reencode_crf():
    g = Graph()
    save_video(g, g.node("X"), 16, "studio/t", crf=12)
    sv = [n for n in g.to_api().values() if n["class_type"] == "SaveVideo"][0]
    assert sv["inputs"]["format.codec.encoding.crf"] == 12.0


# ------------------------------------------------------------------ flows
@pytest.mark.parametrize("flow_id,values", [
    ("wan22_i2v", {"image": "kf.png", "prompt": "p", "seed": 1}),
    ("wan22_i2v", {"image": "kf.png", "end_image": "end.png", "prompt": "p", "seed": 1, "lightning": False,
                   "steps": 20, "split": 10, "cfg": 3.5, "sage": "auto"}),
    ("qwen_edit", {"prompt": "p", "images": ["a.png", "b.png"], "seed": 1}),
    ("qwen_edit", {"prompt": "p", "seed": 1}),
    ("seedvr2_upscale", {"video": "v.mp4", "seed": 1}),
    ("seedvr2_upscale", {"video": "v.mp4", "seed": 1, "chunk_frames": 13, "model": "7b"}),
    ("interpolate", {"video": "v.mp4"}),
    ("ltx23", {"image": "kf.png", "prompt": "p", "seed": 1}),
    ("ltx23", {"image": "kf.png", "prompt": "p", "seed": 1, "audio": "v.wav"}),
])
def test_flows_build(flow_id, values):
    spec = flows.get(flow_id)
    params = flows.validate(spec, values)
    api = spec.build(params, stage).to_api()
    assert api and all("class_type" in n for n in api.values())
    for node in api.values():  # every link points to an existing node
        for v in node["inputs"].values():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int) and isinstance(v[0], str):
                assert v[0] in api


def test_flf2v_switches_node():
    spec = flows.get("wan22_i2v")
    api = spec.build(flows.validate(spec, {"image": "a", "end_image": "b", "prompt": "p", "seed": 1}), stage).to_api()
    assert any(n["class_type"] == "WanFirstLastFrameToVideo" for n in api.values())


def test_flow_param_validation():
    spec = flows.get("wan22_i2v")
    with pytest.raises(InputError):
        flows.validate(spec, {"image": "a", "prompt": "p", "frames": 80})  # not 4n+1
    with pytest.raises(InputError):
        flows.validate(spec, {"image": "a", "prompt": "p", "steps": 4, "split": 4})


def test_oom_fallback_applied():
    spec = flows.get("wan22_i2v")
    p = flows.validate(spec, {"image": "a", "prompt": "p"}, oom_level=1)
    assert p.tiled_decode is True and p.seed is not None


def test_wan_negative_keeps_2d_style():
    from studio.flows.wan import WAN_NEG_2D
    assert "风格" not in WAN_NEG_2D and "画作" not in WAN_NEG_2D and "3D渲染" in WAN_NEG_2D


def test_infinitetalk_windows(monkeypatch):
    from studio.flows import wan
    monkeypatch.setattr(wan, "audio_duration", lambda p: 10.0)  # 250 frames @25fps
    p = wan.InfiniteTalkParams(image="a", audio="b.wav", prompt="p", seed=1)
    assert p.n_windows() == 4  # 81 + 3*72 = 297 >= 250
    api = wan.build_infinitetalk(p, stage).to_api()
    assert sum(n["class_type"] == "WanInfiniteTalkToVideo" for n in api.values()) == 4


def test_animate2_frames_and_context(monkeypatch):
    from studio.flows import wan
    monkeypatch.setattr(wan, "video_frames", lambda p: (150, 30.0))
    p = wan.Animate2Params(image="a.png", video="d.mp4", prompt="p", seed=1)
    api = wan.build_animate2(p, stage).to_api()
    enc = [n for n in api.values() if n["class_type"] == "WanAnimate2ToVideo"][0]
    assert enc["inputs"]["length"] == 149 and (149 - 1) % 4 == 0
    assert any(n["class_type"] == "ContextWindowsManual" for n in api.values())  # >81 frames


def test_h3_flows_restricted_and_lengths():
    from studio.flows.h3 import h3_length
    assert h3_length(5) == 124 and (h3_length(3.3) - 5) % 17 == 0
    for fid, vals in (("h3_i2v", {"image": "a.png", "end_image": "b.png", "prompt": "p", "seed": 1}),
                      ("h3_r2v", {"refs": ["a.png", "b.png"], "prompt": "<Picture 1> walks", "seed": 1})):
        spec = flows.get(fid)
        assert spec.restricted
        api = spec.build(flows.validate(spec, vals), stage).to_api()
        assert any(n["class_type"] in ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo") for n in api.values())
    r2v = [n for n in flows.get("h3_r2v").build(flows.validate(flows.get("h3_r2v"), {
        "refs": ["a.png", "b.png"], "prompt": "p", "seed": 1}), stage).to_api().values()
        if n["class_type"] == "MiniMaxH3ReferenceToVideo"][0]
    assert "ref_images.ref_image_1" in r2v["inputs"]
    sing = flows.get("h3_r2v").build(flows.validate(flows.get("h3_r2v"), {
        "refs": ["a.png"], "prompt": "p", "seed": 1, "audio": "v.wav", "ref_image_size": "max"}), stage).to_api()
    guides = [n for n in sing.values() if n["class_type"] == "MiniMaxH3AddGuide"]
    assert guides and guides[0]["inputs"]["frame_idx"] == 0
    guider = [n for n in sing.values() if n["class_type"] == "BasicGuider"][0]
    assert guider["inputs"]["conditioning"][0] == [k for k, n in sing.items() if n["class_type"] == "MiniMaxH3AddGuide"][0]


def test_singer_must_match_measured_voice(tmp_path):
    from types import SimpleNamespace
    from studio.project import Scene, check_singer
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "music_analysis.json").write_text(json.dumps({"lyrics": {"lines": [
        {"text": "Espera, que me vuelve a escribir.", "start": 1.2, "end": 3.1, "voice": "male", "f0_median": 143.8},
        {"text": "¿Pa' un amigo?", "start": 13.5, "end": 14.2, "voice": "female", "f0_median": 257.0},
    ]}}), encoding="utf-8")
    proj = SimpleNamespace(root=tmp_path, meta={"characters": {"minemi": {"voice": "female"},
                                                               "hugo": {"voice": "male"}}})
    minemi_on_hugo = Scene(id="s01", start=0, end=4.78, method="lipsync", singer="minemi", keyframe={"prompt": "p"})
    with pytest.raises(InputError, match="male"):
        check_singer(proj, minemi_on_hugo)
    check_singer(proj, Scene(id="s01", start=0, end=4.78, method="lipsync", singer="hugo", keyframe={"prompt": "p"}))
    check_singer(proj, Scene(id="s04", start=13.2, end=14.45, method="lipsync", singer="minemi",
                             keyframe={"prompt": "p"}))
    with pytest.raises(InputError, match="singer"):
        check_singer(proj, Scene(id="s05", start=0, end=1, method="lipsync", keyframe={"prompt": "p"}))


def test_crowd_rule_autodetect():
    from studio.project import Scene, is_crowd
    dance = Scene(id="s06", start=0, end=8, keyframe={"prompt": "they slow dance, the crowd around them watching"})
    duo = Scene(id="s02", start=0, end=4, keyframe={"prompt": "two boys at the DJ booth"})
    assert is_crowd(dance) and not is_crowd(duo)
    assert not is_crowd(dance.model_copy(update={"crowd": False}))  # explicit override wins


def _kf(refs=()):
    return {"prompt": "p", "refs": list(refs)}


def test_continuity_chain_and_validation():
    from studio.project import Storyboard, chain_refs, prev_same_location
    sb = Storyboard(song_duration=12, scenes=[
        {"id": "a", "start": 0, "end": 3, "location": "room", "keyframe": _kf()},
        {"id": "b", "start": 3, "end": 6, "location": "hall", "keyframe": _kf()},
        {"id": "c", "start": 6, "end": 9, "location": "room",
         "keyframe": _kf(["keyframes/a/a_keyframe_production.png", "input/character/face.png"])},
        {"id": "d", "start": 9, "end": 12, "location": "room", "continuity": "continue", "keyframe": _kf()},
    ])
    b, c, d = sb.scenes[1:]
    assert prev_same_location(sb, c).id == "a"  # another location may be cut in between
    assert prev_same_location(sb, d).id == "c" and prev_same_location(sb, b) is None
    refs, n = chain_refs("a", c.keyframe.refs, "LAST.png")
    assert refs == ["LAST.png", "input/character/face.png"] and n == 1  # replaces the stale first-frame ref
    assert chain_refs("x", ["r1.png"], "LAST.png") == (["r1.png", "LAST.png"], 2)
    with pytest.raises(ValueError, match="continue"):
        Storyboard(song_duration=6, scenes=[
            {"id": "a", "start": 0, "end": 3, "location": "room", "keyframe": _kf()},
            {"id": "b", "start": 3, "end": 6, "location": "hall", "continuity": "continue", "keyframe": _kf()}])
    with pytest.raises(ValueError, match="max 2 own refs"):
        Storyboard(song_duration=6, scenes=[
            {"id": "a", "start": 0, "end": 3, "location": "room", "keyframe": _kf()},
            {"id": "b", "start": 3, "end": 6, "location": "room", "keyframe": _kf(["r1", "r2", "r3"])}])


def test_staging_rule_only_for_the_same_moment():
    from studio.project import Storyboard, continuity_text, prev_same_location
    sb = Storyboard(song_duration=9, scenes=[
        {"id": "a", "start": 0, "end": 3, "location": "room", "keyframe": _kf()},
        {"id": "b", "start": 3, "end": 6, "location": "room", "keyframe": _kf()},   # cut straight from a
        {"id": "x", "start": 6, "end": 7, "location": "hall", "keyframe": _kf()},
        {"id": "c", "start": 7, "end": 9, "location": "room", "keyframe": _kf()},   # time may have passed
    ])
    b, c = sb.scenes[1], sb.scenes[3]
    assert "ONLY THE CAMERA moves" in continuity_text(sb, b, prev_same_location(sb, b), 1)
    text_c = continuity_text(sb, c, prev_same_location(sb, c), 2)
    assert "image 2" in text_c and "ONLY THE CAMERA" not in text_c


def test_chained_keyframe_is_stale_while_source_clip_rerenders(tmp_path):
    from types import SimpleNamespace
    from studio.project import Storyboard, _keyframe_stale
    sb = Storyboard(song_duration=6, scenes=[
        {"id": "c01", "start": 0, "end": 3, "location": "win", "keyframe": _kf()},
        {"id": "c06", "start": 3, "end": 6, "location": "win", "keyframe": _kf()},
    ])
    done = {"c06/keyframe": ["old_kf.png"]}  # c01's video is pending again (re-render), c06's old keyframe is done
    store = SimpleNamespace(get=lambda k: SimpleNamespace(status="done", outputs=done[k]) if k in done else None)
    proj = SimpleNamespace(root=tmp_path, p=lambda r: tmp_path / r, store=store, selections=lambda: {})
    assert _keyframe_stale(proj, sb, sb.scenes[1], None)  # must NOT feed a video with the old keyframe
    assert not _keyframe_stale(proj, sb, sb.scenes[0], None)


def test_handheld_prop_rule_and_end_frame_pick():
    from studio.continuity import needs_prop_rule, pick_end_frame
    assert needs_prop_rule("Close-up of the boy deleting voice messages on his phone")
    assert not needs_prop_rule("Over-the-shoulder shot: his phone shows the chat")
    assert not needs_prop_rule("On the TV screen two young men kiss")  # a TV may face the camera
    assert not needs_prop_rule("frame edge such as a curtain or garland, never a phone or hands")  # negated
    assert not needs_prop_rule("NO foreground hands, NO foreground phone")
    assert needs_prop_rule("no hands visible, she holds her phone and reads")  # negation does not leak past a comma
    assert pick_end_frame([10, 10, 10, 10]) == 3  # the real end of the shot
    assert pick_end_frame([10, 10, 10, 4]) == 2  # motion-blurred last frame skipped


def test_upscaler_choice_anime_default(tmp_path):
    from types import SimpleNamespace
    from studio.project import Scene, _upscale_job
    proj = SimpleNamespace(root=tmp_path)
    s = Scene(id="s1", start=0, end=4, keyframe=_kf())
    key, kind, params = _upscale_job(proj, s, "raw.mp4", "production", 1)
    assert (key, kind) == ("s1/upscale/production/t1", "video.upscale_anime")  # 2D default: no ghosting
    assert (params["width"], params["height"]) == (1920, 1080)
    key, kind, params = _upscale_job(proj, s.model_copy(update={"upscaler": "seedvr2"}), "raw.mp4", "cinematic", 1)
    assert kind == "flow" and params["flow"] == "seedvr2_upscale" and params["values"]["model"] == "7b"
    assert "engine" not in params["values"] and "anime_model" not in params["values"]


def test_reused_clip_wins_and_skips_generation(tmp_path):
    from types import SimpleNamespace
    from studio.project import Scene, _scene_media
    (tmp_path / "approved.mp4").write_bytes(b"x")
    proj = SimpleNamespace(root=tmp_path, p=lambda r: tmp_path / r, store=SimpleNamespace(get=lambda k: None))
    s = Scene(id="v01", start=0, end=2.4, clip="approved.mp4", keyframe={})
    assert _scene_media(proj, s, {}, None) == str(tmp_path / "approved.mp4")
    assert _scene_media(proj, s.model_copy(update={"clip": "missing.mp4"}), {}, None) is None


def test_url_model_needs_pinned_hash(tmp_path, monkeypatch):
    import shutil
    from types import SimpleNamespace
    from studio.models.registry import ModelSpec, install
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=100e9))  # independent of the host disk
    spec = ModelSpec(id="x", role="r", repo="", file="x.safetensors", dest="upscale_models", size_gb=0.001,
                     license="bsd-3-clause", group="core", url="https://example.invalid/x.pth", convert="safetensors")
    with pytest.raises(InputError, match="sha256"):
        install(spec, tmp_path)


@pytest.mark.slow
def test_anime_upscale_streams_exact_size(tmp_path):
    from studio import config
    from studio.models import registry
    from studio.upscale_anime import upscale
    weights = registry.get("realesr_animevideov3").local_path(config.load().models_dir)
    if not weights.exists():
        pytest.skip("realesr_animevideov3 not installed")
    clip = tmp_path / "in.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=336x192:rate=24:duration=0.5",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    meta = upscale(clip, tmp_path / "out.mp4", weights, 640, 360)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                                       "-show_entries", "stream=width,height,nb_read_frames", "-of", "json",
                                       str(tmp_path / "out.mp4")], capture_output=True, text=True).stdout)
    st = probe["streams"][0]
    assert (st["width"], st["height"], int(st["nb_read_frames"])) == (640, 360, 12) and meta["frames"] == 12


@pytest.mark.slow
def test_last_frame_and_cut_sheets(tmp_path):
    from studio.continuity import Cut, cut_sheets, last_frame
    clip = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=24:duration=2",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    out = last_frame(clip, tmp_path / "kf" / "last.png", end_at=1.5)
    assert out.exists() and not list((tmp_path / "kf").glob("_lastframe_*"))  # temp frames cleaned up
    pages = cut_sheets([Cut("a > b", clip, 1.5, clip, 0.0, True)] * 10, tmp_path / "qc" / "cuts")
    assert [p.name for p in pages] == ["cuts_01.png", "cuts_02.png"]


def test_scene_engine_rules():
    from studio.project import Scene
    with pytest.raises(ValueError):
        Scene(id="x", start=0, end=1, method="flf2v", engine="ltx", keyframe={"prompt": "p"},
              end_keyframe={"prompt": "q"})
    assert Scene(id="y", start=0, end=1, engine="h3", keyframe={"prompt": "p"}).engine == "h3"


def test_ltx_frames_8n_plus_1():
    from studio.flows.ltx import LTXParams
    assert LTXParams(image="a", prompt="p", seconds=9).frames() == 217


# ------------------------------------------------------------------ jobs
def test_store_lifecycle(tmp_path):
    s = JobStore(tmp_path / "j.db")
    j = s.put("a/1", "flow", {"x": 1})
    assert j.status == "pending"
    s.claim("a/1")
    assert s.recover() == 1  # crash recovery
    s.claim("a/1")
    out = tmp_path / "o.txt"
    out.write_text("x")
    s.done("a/1", [str(out)], {"m": 1})
    assert s.put("a/1", "flow", {"x": 1}).status == "done"        # idempotent re-plan
    assert s.put("a/1", "flow", {"x": 2}).status == "pending"     # params changed -> requeue
    assert cache_key("flow", {"x": 1}) != cache_key("flow", {"x": 2})


def test_runner_cache_retry_and_oom(tmp_path):
    s = JobStore(tmp_path / "j.db")
    calls = {"n": 0, "levels": []}
    out = tmp_path / "r.txt"
    out.write_text("ok")

    @runner.handler("t.flaky")
    def flaky(params, ctx):
        calls["n"] += 1
        calls["levels"].append(ctx.oom_level)
        if calls["n"] == 1:
            raise OutOfMemory("CUDA out of memory")
        if calls["n"] == 2:
            raise ExecutionError("transient")
        return runner.HandlerResult([str(out)])

    freed = []
    runner.on_oom(lambda: freed.append(1))
    job = runner.run_job(s, s.put("k1", "t.flaky", {"a": 1}), max_attempts=3, oom_max_attempts=2)
    assert job.status == "done" and calls["levels"] == [0, 1, 1] and freed
    # identical params under another key -> cache hit, handler not called again
    job2 = runner.run_job(s, s.put("k2", "t.flaky", {"a": 1}))
    assert job2.status == "done" and calls["n"] == 3 and job2.meta.get("cache_hit_from") == "k1"


def test_non_retryable_fails_fast(tmp_path):
    s = JobStore(tmp_path / "j.db")

    @runner.handler("t.bad")
    def bad(params, ctx):
        raise InputError("bad input")

    assert runner.run_job(s, s.put("b", "t.bad", {})).status == "failed"
    assert is_oom("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate")


# ------------------------------------------------------------------ lyrics / analysis
SUNO = """[Intro - music box]
¿Esta soy yo?
[Verse 1 - soft]
Tenías ocho años
y unas ceras
[Build]
[Chorus - bright]
Me dibujaste
[End]
"""


def test_suno_lyrics_parse():
    from studio.audio import lyrics
    secs = lyrics.parse(SUNO)
    assert [s.kind for s in secs] == ["intro", "verse", "build", "chorus", "end"]
    assert secs[1].cue == "soft" and secs[1].lines == ["Tenías ocho años", "y unas ceras"]


def test_tempo_stable_despite_missed_downbeat():
    from studio.audio.analyze import tempo_info
    beats = np.arange(0, 60, 0.82)
    downbeats = np.delete(beats[::4], 7)  # one missed downbeat -> an 8-beat "bar"
    t = tempo_info(beats, downbeats)
    assert t["tempo_stable"] and abs(t["bpm"] - 73.17) < 0.1 and t["bpm_double_time"] > 146
    assert t["irregular_bars"]


def test_sections_from_lyrics_cover_song():
    from studio.audio import lyrics
    from studio.audio.analyze import sections_from_lyrics
    secs = lyrics.parse(SUNO)
    lines = [{"section_index": 0, "start": 2.1, "end": 3.0}, {"section_index": 1, "start": 8.1, "end": 9.5},
             {"section_index": 1, "start": 10.1, "end": 12.0}, {"section_index": 3, "start": 20.05, "end": 24.0}]
    downbeats = np.arange(0, 40, 2.0)
    out = sections_from_lyrics(secs, lines, downbeats, 30.0)
    assert out[0]["start"] == 0.0 and out[-1]["end"] == 30.0
    for a, b in zip(out, out[1:]):
        assert a["end"] == b["start"]
    assert [s["kind"] for s in out] == ["intro", "verse", "build", "chorus"]
    assert out[3]["start"] == 20.0  # snapped to the downbeat


# ------------------------------------------------------------------ storyboard / edit
def _scene(i, a, b):
    return {"id": f"s{i}", "start": a, "end": b, "keyframe": {"prompt": "x"}}


def test_storyboard_coverage():
    from studio.project import Storyboard
    Storyboard(song_duration=6.0, scenes=[_scene(1, 0, 2.5), _scene(2, 2.5, 6.0)])
    with pytest.raises(ValueError):
        Storyboard(song_duration=6.0, scenes=[_scene(1, 0, 2.5), _scene(2, 3.0, 6.0)])


def test_storyboard_template_is_valid():
    from studio.project import Storyboard
    tpl = Path(__file__).resolve().parents[1] / "templates" / "storyboard.template.json"
    sb = Storyboard(**json.loads(tpl.read_text(encoding="utf-8")))
    assert {s.method for s in sb.scenes} == {"i2v", "flf2v", "lipsync"}


def test_sage_whitelist_blocks_broken_kernel():
    spec = flows.get("wan22_i2v")
    p = flows.validate(spec, {"image": "a", "prompt": "p", "sage": "sageattn_qk_int8_pv_fp16_cuda"})
    with pytest.raises(InputError):
        spec.build(p, stage)


def test_snap_to_grid_exact():
    from studio.edit import Item, snap_to_grid
    items = [Item(id=str(i), src="x", duration=d) for i, d in enumerate([1.37, 2.11, 0.93, 3.333])]
    snap_to_grid(items, 24, 7.743)
    assert sum(i.frames for i in items) == round(7.743 * 24)


@pytest.mark.slow
def test_assemble_exact_duration(tmp_path):
    from studio import edit
    clips = []
    for i, color in enumerate(["red", "blue"]):
        p = tmp_path / f"c{i}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color={color}:s=640x360:r=16:d=3",
                        "-pix_fmt", "yuv420p", str(p)], check=True)
        clips.append(p)
    song = tmp_path / "song.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=4.37", str(song)], check=True)
    items = [edit.Item(id="a", src=str(clips[0]), duration=2.0),
             edit.Item(id="b", src=str(clips[1]), duration=2.37, transition="xfade", transition_s=0.4)]
    master = edit.assemble(items, song, tmp_path / "work", tmp_path / "master.mov", fps=24, width=640, height=360)
    assert abs(edit.duration(master) - 4.37) <= 1 / 24
    written = edit.write_interchange(items, song, 24, tmp_path / "x", "t")
    assert {p.suffix for p in written} == {".otio", ".edl", ".xml"}  # fcp_xml needs available_range
    data = json.loads((tmp_path / "x" / "t.otio").read_text())
    assert data["OTIO_SCHEMA"].startswith("Timeline")


def test_lipsync_scene_rejects_stillness_suffix():
    """Seen in a04/a06: the 'held image' craft suffix froze the singer's mouth."""
    import pytest
    from studio.project import Scene

    base = dict(id="s1", start=0.0, end=3.0, method="lipsync", singer="minemi",
                keyframe={"prompt": "k", "refs": []})
    Scene(**base, video_prompt="She sings the line with clear, natural lip movement in sync with the voice.")
    with pytest.raises(Exception, match="stillness"):
        Scene(**base, video_prompt="She sings. One small gesture only, everything else stays still. "
                                   "The shot ends on a held image.")
    Scene(**{**base, "clip": "reused.mp4"}, video_prompt="The shot ends on a held image.")  # reused clips: not generated


def test_vocals_at_borrows_the_line_from_another_chorus(tmp_path):
    """The separator lost chorus 2's line (stem silent, voice in the mix): the mouth is driven by chorus 1's take."""
    import subprocess
    from types import SimpleNamespace
    from studio.project import Scene, cut_vocals
    (tmp_path / "audio").mkdir()
    stem = tmp_path / "audio" / "vocals.wav"   # voice only in 1-2 s
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=6", "-af",
                    "volume=0:enable='not(between(t,1,2))'", str(stem)], check=True)
    proj = SimpleNamespace(root=tmp_path)

    def peak(p):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-f", "s16le", "-ac", "1", "-"],
                             capture_output=True, check=True).stdout
        return max(abs(int(v)) for v in np.frombuffer(raw, np.int16))

    s = Scene(id="v07b", start=4, end=5, method="lipsync", singer="minemi", keyframe={})
    own, borrowed = cut_vocals(proj, s), cut_vocals(proj, s.model_copy(update={"vocals_at": 1.0}))
    assert own.name == "v07b.wav" and borrowed != own   # default name unchanged: approved jobs are not reset
    assert peak(own) < 50 < 1000 < peak(borrowed)


def test_default_engine_is_h3_and_restricted_is_opt_in():
    """D20: H3 is the default engine but stays locked until the operator accepts its license."""
    from studio import config
    from studio.project import Scene, restricted_allowed
    assert config.load().video.default_engine == "h3"
    assert Scene(id="a", start=0, end=1, keyframe={"prompt": "p"}).engine == "h3"
    assert Scene(id="b", start=0, end=1, engine="wan", keyframe={"prompt": "p"}).engine == "wan"
    assert restricted_allowed({}) is False
    assert restricted_allowed({"allow_restricted_models": True}) is True
