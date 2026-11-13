"""The pinned CLIP ViT-B/16 checkpoint. Every CLIP load goes through here."""
import torch

MODEL_ID = "openai/clip-vit-base-patch16"
REVISION = "57c216476eefef5ab752ec549e440a49ae4ae5f3"


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(device):
    from transformers import CLIPModel
    return CLIPModel.from_pretrained(MODEL_ID, revision=REVISION).to(device).eval()


def load_tokenizer():
    from transformers import CLIPTokenizer
    return CLIPTokenizer.from_pretrained(MODEL_ID, revision=REVISION)


def load_processor():
    from transformers import CLIPImageProcessor
    return CLIPImageProcessor.from_pretrained(MODEL_ID, revision=REVISION)
