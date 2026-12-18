"""Make a local copy of Molmo2-4B in models/Molmo2-4B that loads with transformers 5.

Every file is linked from the Hugging Face download except processing_molmo2.py, whose constructor is patched."""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vstat.config import MODELS

OLD = """        super().__init__(
            image_processor,
            video_processor,
            tokenizer,
            chat_template=chat_template,
            image_use_col_tokens=image_use_col_tokens,
            use_single_crop_col_tokens=use_single_crop_col_tokens,
            use_single_crop_start_token=use_single_crop_start_token,
            video_use_col_tokens=video_use_col_tokens,
            use_frame_special_tokens=use_frame_special_tokens,
        )
"""
NEW = """        super().__init__(image_processor, video_processor, tokenizer, chat_template=chat_template)
        self.time_mode = kwargs.get("time_mode")
        self.image_use_col_tokens = image_use_col_tokens
        self.use_single_crop_col_tokens = use_single_crop_col_tokens
        self.use_single_crop_start_token = use_single_crop_start_token
        self.video_use_col_tokens = video_use_col_tokens
        self.use_frame_special_tokens = use_frame_special_tokens
"""

src = Path(snapshot_download("allenai/Molmo2-4B"))
dst = Path(MODELS["molmo2-4b"])
dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    target = dst / f.name
    if target.exists() or target.is_symlink():
        target.unlink()
    if f.name == "processing_molmo2.py":
        code = f.read_text()
        assert OLD in code, "processing_molmo2.py has changed upstream; check the patch"
        target.write_text(code.replace(OLD, NEW))
    else:
        target.symlink_to(f.resolve())
print(f"Molmo2-4B ready in {dst}")
