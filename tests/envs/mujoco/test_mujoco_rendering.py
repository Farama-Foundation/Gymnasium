import os
import tempfile
import warnings

import glfw
import mujoco
import numpy as np
import pytest

import gymnasium
from gymnasium.envs.mujoco.mujoco_env import DEFAULT_SIZE
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer, OffScreenViewer

ASSET_PATH = os.path.join(
    os.path.dirname(__file__), "assets", "walker2d_v5_uneven_feet.xml"
)
DEFAULT_MAX_GEOMS = 1000


class ExposedViewerRenderer(MujocoRenderer):
    """Expose the viewer for testing to avoid warnings."""

    def get_viewer(self, render_mode: str):
        return self._get_viewer(render_mode)


@pytest.fixture(scope="module")
def model():
    """Initialize a model."""
    model = mujoco.MjModel.from_xml_path(ASSET_PATH)
    model.vis.global_.offwidth = DEFAULT_SIZE
    model.vis.global_.offheight = DEFAULT_SIZE
    return model


@pytest.fixture(scope="module")
def data(model):
    """Initialize data."""
    return mujoco.MjData(model)


@pytest.mark.parametrize("width", [10, 100, 200, 480])
@pytest.mark.parametrize("height", [10, 100, 200, 480])
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_offscreen_viewer_custom_dimensions(
    model: mujoco.MjModel, data: mujoco.MjData, width: int, height: int
):
    """Test that the offscreen viewer has the correct dimensions."""

    # initialize viewer
    viewer = OffScreenViewer(model, data, width=width, height=height)

    # assert viewer dimensions
    assert viewer.viewport.width == width
    assert viewer.viewport.height == height

    # check that the render method returns an image of the correct shape
    img = viewer.render(render_mode="rgb_array")
    assert img.shape == (height, width, 3)

    # close viewer after usage
    viewer.close()


def test_offscreen_viewer_grows_framebuffer(model: mujoco.MjModel, data: mujoco.MjData):
    """Test that the offscreen viewer grows the framebuffer to fit the viewport."""
    # request a viewport larger than the framebuffer declared by the model
    model_offwidth = model.vis.global_.offwidth
    model_offheight = model.vis.global_.offheight
    width = model_offwidth + 160
    height = model_offheight + 120

    # initialize viewer
    viewer = OffScreenViewer(model, data, width=width, height=height)

    # the offscreen framebuffer must have been grown to fit the viewport
    assert viewer.con.offWidth >= width
    assert viewer.con.offHeight >= height
    # without modifying the (caller-owned) model
    assert model.vis.global_.offwidth == model_offwidth
    assert model.vis.global_.offheight == model_offheight

    # check that the render method returns an image of the correct shape
    img = viewer.render(render_mode="rgb_array")
    assert img.shape == (height, width, 3)

    # the rendered frame must be pixel-identical to one produced by a viewer whose
    # model declared a large enough framebuffer upfront (with black bands they differ)
    try:
        model.vis.global_.offwidth = width
        model.vis.global_.offheight = height
        grown_viewer = OffScreenViewer(model, data, width=width, height=height)
        assert np.array_equal(img, grown_viewer.render(render_mode="rgb_array"))
        grown_viewer.close()
    finally:
        # the model fixture is module-scoped, so restore it for later tests
        model.vis.global_.offwidth = model_offwidth
        model.vis.global_.offheight = model_offheight

    viewer.close()


def test_offscreen_viewer_segmentation(model: mujoco.MjModel):
    """Test that segmentation rendering returns the (objtype, objid) of each pixel."""
    # own forwarded data, so geoms sit at their initial poses in front of the camera
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    viewer = OffScreenViewer(model, data, width=100, height=80)

    seg = viewer.render(render_mode="rgb_array", segmentation=True)

    assert seg.shape == (80, 100, 2)
    assert seg.dtype == np.int32
    background = (-1, -1)
    geoms = {(int(mujoco.mjtObj.mjOBJ_GEOM), i) for i in range(model.ngeom)}
    pixels = set(map(tuple, seg.reshape(-1, 2).tolist()))
    assert pixels <= geoms | {background}
    assert len(pixels & geoms) > 1

    viewer.close()


@pytest.mark.parametrize(
    "env_id",
    [
        "Ant",
        "HalfCheetah",
        "Hopper",
        "Humanoid",
        "HumanoidStandup",
        "InvertedDoublePendulum",
        "InvertedPendulum",
        "Pusher",
        "Reacher",
        "Swimmer",
        "Walker2d",
    ],
)
@pytest.mark.parametrize("version", ["v4", "v5"])
def test_mujoco_metadata_render_modes(env_id, version):
    if env_id == "Pusher" and version == "v4":
        pytest.skip()
    env = gymnasium.make(f"{env_id}-{version}")
    assert env.metadata["render_modes"] == [
        "human",
        "rgb_array",
        "depth_array",
        "rgbd_tuple",
    ]
    env.close()


@pytest.mark.parametrize(
    "render_mode", ["human", "rgb_array", "depth_array", "rgbd_tuple"]
)
@pytest.mark.parametrize("max_geom", [10, 100, 1000, 10000])
def test_max_geom_attribute(
    model: mujoco.MjModel, data: mujoco.MjData, render_mode: str, max_geom: int
):
    """Test that the max_geom attribute is set correctly."""

    # initialize renderer
    renderer = ExposedViewerRenderer(
        model, data, width=DEFAULT_SIZE, height=DEFAULT_SIZE, max_geom=max_geom
    )

    # assert max_geom attribute
    assert renderer.max_geom == max_geom

    # initialize viewer via render
    viewer = renderer.get_viewer(render_mode)

    # assert that max_geom is set correctly in the viewer scene
    assert viewer.scn.maxgeom == max_geom

    # close viewer after usage
    viewer.close()


@pytest.mark.parametrize(
    "render_mode", ["human", "rgb_array", "depth_array", "rgbd_tuple"]
)
def test_add_markers(model: mujoco.MjModel, data: mujoco.MjData, render_mode: str):
    """Test that the add_markers function works correctly."""
    # initialize renderer
    renderer = ExposedViewerRenderer(
        model, data, width=DEFAULT_SIZE, height=DEFAULT_SIZE, max_geom=10
    )
    # initialize viewer via render
    viewer = renderer.get_viewer(render_mode)
    viewer.add_marker(
        pos=np.array([0, 0, 0]),
        size=np.array([1, 1, 1]),
        rgba=np.array([1, 0, 0, 1]),
    )
    args = () if render_mode == "human" else (render_mode,)
    viewer.render(*args)  # We need to render to trigger the marker addition in MuJoCo
    # close viewer after usage
    assert len(viewer._markers) == 0, "Markers should be cleared after rendering."
    viewer.close()


@pytest.mark.parametrize(
    "render_mode", ["human", "rgb_array", "depth_array", "rgbd_tuple"]
)
def test_add_overlay(model: mujoco.MjModel, data: mujoco.MjData, render_mode: str):
    """Test that overlays added via add_overlay are cleared after rendering."""
    renderer = ExposedViewerRenderer(
        model, data, width=DEFAULT_SIZE, height=DEFAULT_SIZE, max_geom=10
    )
    viewer = renderer.get_viewer(render_mode)
    args = () if render_mode == "human" else (render_mode,)
    try:
        plain = viewer.render(*args)
        viewer.add_overlay(mujoco.mjtGridPos.mjGRID_TOPLEFT, "step 0", "info")
        viewer.render(*args)
        assert len(viewer._overlays) == 0, "Overlays should be cleared after rendering."

        if render_mode == "rgb_array":
            after = viewer.render(*args)
            np.testing.assert_array_equal(after, plain)
    finally:
        viewer.close()


def test_capture_frame(
    model: mujoco.MjModel, data: mujoco.MjData, tmp_path, monkeypatch
):
    """Test that the capture key of the human viewer saves the frame into the temporary directory."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    renderer = ExposedViewerRenderer(
        model, data, width=DEFAULT_SIZE, height=DEFAULT_SIZE
    )
    viewer = renderer.get_viewer("human")
    viewer.render()
    viewer._key_callback(viewer.window, glfw.KEY_T, 0, glfw.RELEASE, 0)
    viewer.close()
    assert (tmp_path / "frame_0000000.png").is_file()


@pytest.mark.parametrize(
    "render_mode", ["human", "rgb_array", "depth_array", "rgbd_tuple"]
)
def test_camera_id(render_mode: str):
    """Assert that the camera_id parameter works correctly."""
    env_a = gymnasium.make("Ant-v5", camera_id=0, render_mode=render_mode).unwrapped
    env_b = gymnasium.make("Ant-v5", camera_id=0, render_mode=render_mode).unwrapped
    env_c = gymnasium.make("Ant-v5", camera_id=-1, render_mode=render_mode).unwrapped

    assert env_a.mujoco_renderer.camera_id == env_b.mujoco_renderer.camera_id
    assert env_a.mujoco_renderer.camera_id != env_c.mujoco_renderer.camera_id

    if render_mode == "rgbd_tuple":
        rgb_a, depth_a = env_a.render()
        rgb_b, depth_b = env_b.render()
        rgb_c, depth_c = env_c.render()
        assert (rgb_a == rgb_b).all()
        assert (depth_a == depth_b).all()
        assert (rgb_a != rgb_c).any()
        assert (depth_a != depth_c).any()

    elif render_mode != "human":
        assert (env_a.render() == env_b.render()).all()
        assert (env_a.render() != env_c.render()).any()
    else:
        env_d = gymnasium.make(
            "Ant-v5", camera_name="track", render_mode="human"
        ).unwrapped
        try:
            env_a.render()
            env_c.render()
            env_d.render()
            assert (
                env_a.mujoco_renderer.viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED
            )
            assert env_a.mujoco_renderer.viewer.cam.fixedcamid == 0
            assert (
                env_c.mujoco_renderer.viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FREE
            )
            assert env_c.mujoco_renderer.viewer.cam.fixedcamid == -1
            assert (
                env_d.mujoco_renderer.viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED
            )
            assert env_d.mujoco_renderer.viewer.cam.fixedcamid == 0
            # Tab switching must still work interactively after initial camera selection
            viewer = env_a.mujoco_renderer.viewer
            viewer._key_callback(viewer.window, glfw.KEY_TAB, 0, glfw.RELEASE, 0)
            assert viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FREE
            assert viewer.cam.fixedcamid == -1
        finally:
            for env in (env_a, env_c, env_d):
                if env.mujoco_renderer.viewer is not None:
                    env.mujoco_renderer.viewer.free()


def test_rgbd_tuple():
    """Assert that rgbd_tuple is the proper combination of rgb and depth images as tuple"""
    env_a = gymnasium.make("Ant-v5", render_mode="rgbd_tuple").unwrapped
    env_b = gymnasium.make("Ant-v5", render_mode="rgb_array").unwrapped
    env_c = gymnasium.make("Ant-v5", render_mode="depth_array").unwrapped

    rgb_a, depth_a = env_a.render()
    rgb_b = env_b.render()
    depth_c = env_c.render()

    assert isinstance(rgb_a, np.ndarray)
    assert isinstance(depth_c, np.ndarray)
    assert rgb_a.dtype == np.uint8
    assert depth_a.dtype == np.float32
    assert rgb_a.ndim == 3
    assert depth_a.ndim == 2

    assert (rgb_a == rgb_b).all()
    assert (depth_a == depth_c).all()


@pytest.mark.parametrize("render_mode", ["rgb_array", "depth_array", "rgbd_tuple"])
def test_mujoco_renderer_recovers_context(render_mode):
    """Cached viewers recover after another OpenGL context becomes current."""
    env = gymnasium.make(
        "InvertedPendulum-v5", render_mode=render_mode, width=64, height=64
    )
    other_context = None
    try:
        env.reset(seed=42)
        expected = env.render()
        other_context = mujoco.GLContext(64, 64)
        other_context.make_current()
        actual = env.render()
        if render_mode == "rgbd_tuple":
            for image, reference in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(image, reference)
        else:
            np.testing.assert_array_equal(actual, expected)
    finally:
        if other_context is not None:
            other_context.free()
        env.close()


@pytest.mark.parametrize("render_mode", ["rgb_array", "depth_array", "rgbd_tuple"])
def test_closing_one_env_preserves_other_offscreen_rendering(render_mode: str):
    """Closing one MuJoCo environment must not break rendering of other live environments."""
    env1 = gymnasium.make("Hopper-v5", render_mode=render_mode, width=64, height=64)
    env2 = gymnasium.make("Hopper-v5", render_mode=render_mode, width=64, height=64)
    try:
        env1.reset(seed=0)
        env2.reset(seed=1)
        expected = env1.render()
        _ = env2.render()

        with warnings.catch_warnings():
            warnings.simplefilter("error", glfw.GLFWError)
            env2.close()
            actual = env1.render()

        if render_mode == "rgbd_tuple":
            for image, reference in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(image, reference)
        else:
            np.testing.assert_array_equal(actual, expected)
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("error", glfw.GLFWError)
            env1.close()
            env2.close()


@pytest.mark.parametrize("close_action", ["close", "window_close", "escape"])
def test_closing_human_viewer_preserves_other_envs(close_action: str):
    """Closing a WindowViewer via close(), window close button, or Escape must not affect other viewers."""
    offscreen_env = gymnasium.make(
        "Hopper-v5", render_mode="rgb_array", width=64, height=64
    )
    human_env = gymnasium.make("Ant-v5", render_mode="human", width=160, height=120)
    try:
        offscreen_env.reset(seed=0)
        expected = offscreen_env.render()
        human_env.reset(seed=0)
        viewer = human_env.unwrapped.mujoco_renderer.viewer

        with warnings.catch_warnings():
            warnings.simplefilter("error", glfw.GLFWError)
            if close_action == "close":
                human_env.close()
            elif close_action == "window_close":
                viewer._paused = True
                glfw.set_window_should_close(viewer.window, True)
                human_env.render()
                assert viewer.window is None
                human_env.render()
            elif close_action == "escape":
                viewer._key_callback(viewer.window, glfw.KEY_ESCAPE, 0, glfw.RELEASE, 0)
                human_env.render()
                assert viewer.window is None
                human_env.render()

            actual = offscreen_env.render()

        np.testing.assert_array_equal(actual, expected)
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("error", glfw.GLFWError)
            human_env.close()
            offscreen_env.close()


@pytest.mark.parametrize("render_mode", ["rgb_array", "depth_array", "rgbd_tuple"])
def test_mujoco_renderer_recreates_viewer_after_close(render_mode: str):
    """Rendering after env.close() recreates the viewer instead of reading from a freed context."""
    env = gymnasium.make("Hopper-v5", render_mode=render_mode, width=64, height=64)
    try:
        env.reset(seed=0)
        expected = env.render()
        env.close()

        env.reset(seed=0)
        actual = env.render()
        if render_mode == "rgbd_tuple":
            for image, reference in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(image, reference)
        else:
            np.testing.assert_array_equal(actual, expected)
    finally:
        env.close()
