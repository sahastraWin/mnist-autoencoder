import gzip
import hashlib
import io
import urllib.error

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image, ImageDraw

from src.models import data_pipeline as data
from src.models.data_pipeline import DatasetUnavailable, Split, build_pipeline, load_dataset, parse_idx, shift
from src.models.imaging import UnusableImage, prepare_image


def idx(array):
    header = bytes([0, 0, 8, array.ndim]) + b"".join(int(n).to_bytes(4, "big") for n in array.shape)
    return gzip.compress(header + array.astype(np.uint8).tobytes())


@pytest.fixture
def server(monkeypatch):
    """Serves a tiny dataset under the real names, with matching checksums."""
    monkeypatch.setattr(data, "N_VAL", 5)
    rng = np.random.default_rng(0)
    files, asked = {}, []
    for name, n in (("train", 20), ("t10k", 8)):
        files[f"{name}-images-idx3-ubyte.gz"] = idx(rng.integers(0, 256, (n, 28, 28)))
        files[f"{name}-labels-idx1-ubyte.gz"] = idx(np.arange(n) % 10)
    sums = {f: {"mnist": hashlib.md5(files[f]).hexdigest()} for f in data.FILES}
    monkeypatch.setattr(data, "FILES", sums)

    def urlopen(url, timeout):
        asked.append(url)
        return io.BytesIO(files[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    return files, asked


def test_download_split_and_cache(server, tmp_path):
    _, asked = server
    a = load_dataset("mnist", tmp_path, seed=1)
    assert [len(s.labels) for s in (a.train, a.val, a.test)] == [15, 5, 8]
    assert len(asked) == 4
    b = load_dataset("mnist", tmp_path, seed=1)
    assert len(asked) == 4  # read from disk
    np.testing.assert_array_equal(a.val.images, b.val.images)
    together = np.concatenate([a.train.images, a.val.images]).reshape(20, -1)
    assert len(np.unique(together, axis=0)) == 20  # nothing is in both


def test_a_damaged_file_is_downloaded_again(server, tmp_path):
    _, asked = server
    load_dataset("mnist", tmp_path)
    (tmp_path / "mnist" / "t10k-labels-idx1-ubyte.gz").write_bytes(b"half a fi")
    load_dataset("mnist", tmp_path)
    assert len(asked) == 5


def test_wrong_or_missing_downloads(server, tmp_path, monkeypatch):
    files, _ = server
    files["train-images-idx3-ubyte.gz"] = b"<html>Please sign in to the wifi"
    with pytest.raises(DatasetUnavailable, match="damaged"):
        load_dataset("mnist", tmp_path)
    assert not list(tmp_path.rglob("*.gz"))

    def offline(url, timeout):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(data.urllib.request, "urlopen", offline)
    with pytest.raises(DatasetUnavailable, match="internet"):
        load_dataset("mnist", tmp_path)


def test_idx_format():
    array = np.arange(24).reshape(2, 3, 4)
    np.testing.assert_array_equal(parse_idx(idx(array)), array)
    with pytest.raises(DatasetUnavailable):
        parse_idx(gzip.compress(b"something else"))


def test_pipeline_gives_every_image_once_in_a_new_order():
    images = np.zeros((50, 28, 28), np.uint8)
    images[:, 0, 0] = np.arange(50)
    pipeline = build_pipeline(Split(images, np.arange(50) % 10), 16)
    rounds = []
    for _ in range(2):
        sizes, seen = [], []
        for x in pipeline:
            sizes.append(len(x))
            ids = np.round(x.numpy()[:, 0] * 255).astype(int)
            seen += ids.tolist()
        assert sizes == [16, 16, 16, 2] and sorted(seen) == list(range(50))
        rounds.append(seen)
    assert rounds[0] != rounds[1]


def test_shift_moves_but_never_mirrors():
    image = np.zeros((28, 28), np.float32)
    image[10:18, 10] = 1  # an L
    image[17, 10:15] = 1
    places = set()
    for _ in range(40):
        moved = shift(tf.constant(image.ravel()))
        rows, columns = np.nonzero(moved.numpy().reshape(28, 28))
        places.add((int(rows.min()), int(columns.min())))
        cut = moved.numpy().reshape(28, 28)[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
        np.testing.assert_array_equal(cut, image[10:18, 10:15])
    assert len(places) > 5 and all(8 <= r <= 12 and 8 <= c <= 12 for r, c in places)


def drawing(ink="black", paper="white", box=(20, 30, 60, 150), mode="RGB", size=(300, 300), kind="PNG"):
    picture = Image.new(mode, size, paper)
    ImageDraw.Draw(picture).rectangle(box, fill=ink)
    out = io.BytesIO()
    picture.save(out, kind)
    return out.getvalue()


@pytest.mark.parametrize(
    "picture",
    [
        drawing(),
        drawing(ink="white", paper="black"),
        drawing(box=(200, 150, 240, 270)),  # in another corner
        drawing(ink=(0, 0, 0, 255), paper=(0, 0, 0, 0), mode="RGBA"),  # a canvas without a background
        drawing(ink="#777777", paper="#dddddd"),  # faint pencil
    ],
)
def test_every_way_of_drawing_gives_the_same_digit(picture):
    out = prepare_image(picture, "mnist")
    rows, columns = np.nonzero(out > 100)
    assert out.shape == (28, 28) and out.max() == 255
    assert np.ptp(rows) + 1 == 20  # scaled to 20 pixels
    assert abs(rows.mean() - 13.5) <= 1 and abs(columns.mean() - 13.5) <= 1


def test_clothes_fill_the_image():
    out = prepare_image(drawing(box=(50, 50, 250, 150)), "fashion_mnist")
    assert np.ptp(np.nonzero(out > 100)[1]) + 1 == 28


def test_a_dot_and_a_hairline_work():
    assert prepare_image(drawing(box=(150, 150, 151, 151)), "mnist").max() == 255
    assert prepare_image(drawing(box=(10, 150, 290, 150)), "mnist").max() == 255


@pytest.mark.parametrize(
    ("picture", "message"),
    [
        (drawing(ink="white"), "empty"),
        (b"not an image", "cannot|can be read"),
        (drawing()[:200], "can be read"),
        (drawing(size=(6001, 10), box=(1, 1, 5, 5)), "larger"),
    ],
)
def test_unusable_images(picture, message):
    with pytest.raises(UnusableImage, match=message):
        prepare_image(picture, "mnist")
