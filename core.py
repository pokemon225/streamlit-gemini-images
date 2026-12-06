"""Gemini image generation helpers shared by the Streamlit UI."""

from dataclasses import dataclass, field
from io import BytesIO

from google import genai
from google.genai import types
from PIL import Image, ImageOps

DEFAULT_MODELS = [
    "gemini-nano-banana-2.1",
    "gemini-3.1-flash-image",
    "gemini-3-pro-image",
]

SUPPORTED_RATIOS = ["1:1", "1:4", "4:1", "1:8", "8:1", "2:3", "3:2", "3:4", "4:3",
                    "4:5", "5:4", "9:16", "16:9", "21:9"]
IMAGE_SIZES = ["1K", "2K", "4K"]
IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "gif", "svg"]


@dataclass
class GenerationResult:
    images: list[Image.Image] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    generated_sizes: list[tuple[int, int]] = field(default_factory=list)
    # The model's raw reply (with thought signatures). Send it back unchanged on the next turn.
    model_content: types.Content | None = None
    user_content: types.Content | None = None


def get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def list_image_models(api_key: str) -> list[str]:
    """Return image-capable model ids available to this key (best effort)."""
    client = get_client(api_key)
    names = []
    for model in client.models.list():
        name = (model.name or "").removeprefix("models/")
        if "image" in name or "banana" in name:
            names.append(name)
    return sorted(set(names))


def load_svg(data: bytes, render_size: int, background: tuple[int, int, int]) -> Image.Image:
    """Rasterize an SVG (Gemini doesn't accept SVG) so its longest side is render_size."""
    import pymupdf

    with pymupdf.open(stream=data, filetype="svg") as doc:
        page = doc[0]
        zoom = render_size / max(page.rect.width, page.rect.height)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=True)
        img = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)

    # Flatten transparency onto the background color
    canvas = Image.new("RGBA", img.size, (*background, 255))
    return Image.alpha_composite(canvas, img).convert("RGB")


def load_image(name: str, data: bytes, svg_render_size: int = 1024,
               svg_background: tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Open an uploaded image upright (EXIF orientation applied); SVGs are rasterized."""
    if name.lower().endswith(".svg"):
        return load_svg(data, svg_render_size, svg_background)
    img = Image.open(BytesIO(data))
    img = ImageOps.exif_transpose(img)
    img.load()
    return img


def closest_aspect_ratio(width: int, height: int) -> str:
    target = width / height

    def value(r: str) -> float:
        w, h = map(int, r.split(":"))
        return w / h

    return min(SUPPORTED_RATIOS, key=lambda r: abs(value(r) - target))


def choose_image_size(width: int, height: int) -> str:
    # Pick a tier that generates at least as large as the target, so we only downscale
    longest = max(width, height)
    if longest <= 1024:
        return "1K"
    if longest <= 2048:
        return "2K"
    return "4K"


def fit_image(image: Image.Image, size: tuple[int, int], mode: str,
              pad_color: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    if mode == "pad":
        return ImageOps.pad(image, size, Image.LANCZOS, color=pad_color)
    if mode == "stretch":
        return image.resize(size, Image.LANCZOS)
    return ImageOps.contain(image, size, Image.LANCZOS)


def user_turn(prompt: str, images: list[Image.Image]) -> types.Content:
    """Build one user turn: the prompt text followed by the images, in order."""
    parts = [types.Part.from_text(text=prompt)]
    parts += [types.Part.from_bytes(data=to_png_bytes(img), mime_type="image/png") for img in images]
    return types.Content(role="user", parts=parts)


def generate(
    api_key: str,
    model: str,
    prompt: str,
    images: list[Image.Image],
    aspect_ratio: str,
    image_size: str,
    temperature: float | None = None,
    history: list[types.Content] | None = None,
) -> GenerationResult:
    """Call Gemini once and return the raw generated images and any text.

    history holds earlier turns (user and model Content, alternating) for a revision.
    """
    client = get_client(api_key)
    contents = [*(history or []), user_turn(prompt, images)]

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            response_modalities=["TEXT", "IMAGE"],
            temperature=temperature,
            image_config=types.ImageConfig(
                aspect_ratio=aspect_ratio,
                image_size=image_size,
            ),
        ),
    )

    result = GenerationResult(user_content=contents[-1])
    if not response.candidates or not response.candidates[0].content:
        return result

    result.model_content = response.candidates[0].content
    for part in result.model_content.parts or []:
        if part.thought:  # interim "thinking" images/text are not results
            continue
        if part.text:
            result.texts.append(part.text)
        if part.inline_data:
            image = Image.open(BytesIO(part.inline_data.data))
            image.load()
            result.images.append(image)
            result.generated_sizes.append(image.size)
    return result


def to_png_bytes(image: Image.Image) -> bytes:
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
