import os
import re

import click
import numpy as np
import pandas as pd

session_debug = []

def debug(msg):
    # Always kept for session.log; only shown in the console with --verbose.
    if console.verbose:
        click.echo(msg)
    session_debug.append(msg)

from pathlib import Path

from PIL import Image

from . import console, dbimutils, onnx_loader

tag_escape_pattern = re.compile(r'([\\()])')

CHANNELS_FIRST_MESSAGE = (
    "This model uses a channels-first input layout, which is not supported yet. "
    "Support is TBD. Please choose a supported model."
)


def check_input_layout(shape):
    """Refuse channels-first models (input [batch, 3, height, width], e.g. canary).

    The image code below only handles channels-last input [batch, height, width, 3].
    """
    if len(shape) == 4 and shape[1] == 3 and shape[3] != 3:
        raise click.ClickException(CHANNELS_FIRST_MESSAGE)


def cuda_options(gpu_memory_limit=None):
    """Graphics card settings for onnxruntime. gpu_memory_limit is in GB; 0 or None means no limit.

    kSameAsRequested makes onnxruntime take only the memory it needs instead of
    doubling its reserve each time it grows.
    """
    options = {'arena_extend_strategy': 'kSameAsRequested'}
    if gpu_memory_limit:
        options['gpu_mem_limit'] = str(int(float(gpu_memory_limit) * 1024 ** 3))
    return options


def scores_by_name(names, scores, ratingsflag, numberofratings):
    """Pair each tag name with its score: (ratings, tags), or (None, tags) for models without ratings.

    Same result as building a pandas table of names and scores and turning it
    into dicts, only faster.
    """
    values = scores.tolist()
    if len(values) != len(names):
        raise ValueError(f"Length of values ({len(values)}) does not match length of index ({len(names)})")
    if ratingsflag:
        # first X items are for rating, the rest are regular tags
        ratings = dict(zip(names[:numberofratings], values[:numberofratings]))
        tags = dict(zip(names[numberofratings:], values[numberofratings:]))
        return ratings, tags
    return None, dict(zip(names, values))  # all tags are regular tags


use_cpu = True

if use_cpu:
    tf_device_name = '/cpu:0'
else:
    tf_device_name = '/gpu:0'


class WaifuDiffusionInterrogator:
    def __init__(
            self,
            name: str,
            model_file: str,
            tags_file: str,
            folder: str,
            ratingsflag: bool,
            numberofratings: int,
            **kwargs
    ) -> None:
        self.name = name
        self.model_file = model_file
        self.tags_file = tags_file
        self.folder = folder
        self.ratingsflag = ratingsflag
        self.numberofratings = numberofratings
        self.kwargs = kwargs

    def findpaths(self) -> tuple[os.PathLike, os.PathLike]:
        debug(f"DEBUG: Loading {self.name} model file from {self.kwargs['repo_id']}")

        model_file = Path('./model/' + self.folder + '/' + self.model_file)
        tags_file = Path('./model/' + self.folder + '/' + self.tags_file)
        return model_file, tags_file

    def load(self, cpu=True, gpu_memory_limit=None) -> None:
        model_file, tags_file = self.findpaths()
        debug(f"DEBUG: model path = {model_file}")
        debug(f"DEBUG: model exists = {model_file.exists()}")
        debug(f"DEBUG: tags path = {tags_file}")
        debug(f"DEBUG: tags exists = {tags_file.exists()}")

        debug("DEBUG: checking if onnxruntime is installed...")
        installed = onnx_loader.is_installed('onnxruntime')
        debug(f"DEBUG: onnxruntime installed = {installed}")

        if not installed:
            debug("DEBUG: onnxruntime not found, attempting install...")
            package = os.environ.get('ONNXRUNTIME_PACKAGE', 'onnxruntime-gpu')
            onnx_loader.run_pip(f'install {package}', 'onnxruntime')

        debug("DEBUG: about to import onnxruntime...")
        try:
            import onnxruntime
            debug(f"DEBUG: onnxruntime imported, version = {onnxruntime.__version__}")
            if not console.verbose:
                # Hide onnxruntime's own warnings; errors still show.
                onnxruntime.set_default_logger_severity(3)
            InferenceSession = onnxruntime.InferenceSession
            debug("DEBUG: InferenceSession obtained")
        except Exception as e:
            debug("DEBUG: import failed!")
            click.echo(repr(e))
            raise

        providers = [('CUDAExecutionProvider', cuda_options(gpu_memory_limit)), 'CPUExecutionProvider']
        if cpu:
            providers.pop(0)
        debug(f"DEBUG: using providers = {providers}")

        try:
            self.model = InferenceSession(str(model_file), providers=providers)
            if console.verbose:
                click.echo(f'DEBUG: Loaded {self.name} model from {model_file}')
        except Exception as e:
            debug("DEBUG: InferenceSession failed!")
            click.echo(repr(e))
            raise

        # Stop before anything is sent to Hydrus if the model's layout isn't supported.
        check_input_layout(self.model.get_inputs()[0].shape)

        # Read every column as plain text so tag names like "nan" or "none"
        # are never turned into empty values.
        self.tags = pd.read_csv(tags_file, keep_default_na=False, dtype=str)
        debug("DEBUG: tags CSV loaded")

    def interrogate(
            self,
            image: Image
    ) -> tuple[
        dict[str, float],  # rating confidents
        dict[str, float]  # tag confidents
    ]:
        # ... rest of the interrogate method stays the same ...
        # init model
        if not hasattr(self, 'model') or self.model is None:
            self.load()

        # code for converting the image and running the model is taken from the link below
        # thanks, SmilingWolf!
        # https://huggingface.co/spaces/SmilingWolf/wd-v1-4-tags/blob/main/app.py

        return self.predict(self.prepare(image))

    def prepare(self, image: Image) -> np.ndarray:
        """Turn an image into the model's input (a batch of one). Safe to call from a background thread."""
        if not hasattr(self, 'model') or self.model is None:
            self.load()

        # convert an image to fit the model
        _, height, _, _ = self.model.get_inputs()[0].shape

        # alpha to white
        image = image.convert('RGBA')
        new_image = Image.new('RGBA', image.size, 'WHITE')
        new_image.paste(image, mask=image)
        image = new_image.convert('RGB')
        image = np.asarray(image)

        # PIL RGB to OpenCV BGR
        image = image[:, :, ::-1]

        image = dbimutils.make_square(image, height)
        image = dbimutils.smart_resize(image, height)
        image = image.astype(np.float32)
        image = np.expand_dims(image, 0)
        return image

    def predict(self, image: np.ndarray) -> tuple[dict[str, float] | None, dict[str, float]]:
        """Run the model on an input from prepare(). Returns (ratings, tags) with their scores."""
        if not hasattr(self, 'model') or self.model is None:
            self.load()

        # evaluate model
        input_name = self.model.get_inputs()[0].name
        label_name = self.model.get_outputs()[0].name
        confidents = self.model.run([label_name], {input_name: image})[0]

        return scores_by_name(self.tag_names(), confidents[0], self.ratingsflag, self.numberofratings)

    def tag_names(self) -> list[str]:
        if getattr(self, '_tag_names', None) is None:
            self._tag_names = self.tags['name'].tolist()
        return self._tag_names
