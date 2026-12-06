import io

import torch
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForCausalLM, AutoTokenizer

from app.bigram_model import BigramModel
from app.embedding_model import EmbeddingModel
from app.cnn_model import CNNClassifier
from app.gan_model import Generator

app = FastAPI()

corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. \
It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

bigram_model = BigramModel(corpus)
embedding_model = EmbeddingModel()

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
cnn_classifier = CNNClassifier(num_classes=10)
cnn_classifier.load_state_dict(torch.load("app/cnn_weights.pth", map_location="cpu"))
cnn_classifier.eval()

image_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

GAN_Z_DIM = 100
gan_generator = Generator(z_dim=GAN_Z_DIM)
gan_generator.load_state_dict(torch.load("app/gan_generator_weights.pth", map_location="cpu"))
gan_generator.eval()

class TextGenerationRequest(BaseModel):
    start_word: str
    length: int

class EmbeddingRequest(BaseModel):
    word: str

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/generate")
def generate_text(request: TextGenerationRequest):
    generated_text = bigram_model.generate_text(request.start_word, request.length)
    return {"generated_text": generated_text}

@app.post("/embedding")
def get_embedding(request: EmbeddingRequest):
    embedding = embedding_model.get_embedding(request.word)
    return {"word": request.word, "embedding": embedding}

@app.post("/classify-image")
async def classify_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = image_transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = cnn_classifier(tensor)
        _, predicted = torch.max(outputs, 1)

    predicted_class = CIFAR10_CLASSES[predicted.item()]
    return {"predicted_class": predicted_class}

@app.get("/generate-digit")
def generate_digit():
    with torch.no_grad():
        noise = torch.randn(1, GAN_Z_DIM)
        fake_image = gan_generator(noise)  # shape (1, 1, 28, 28), values in [-1, 1]

    # Undo the Tanh normalization: [-1, 1] -> [0, 1] -> [0, 255]
    image_tensor = (fake_image.squeeze(0).squeeze(0) * 0.5 + 0.5).clamp(0, 1)
    image_array = (image_tensor.numpy() * 255).astype("uint8")
    image = Image.fromarray(image_array, mode="L")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return StreamingResponse(buffer, media_type="image/png")
from app.energy_model import EnergyModel, generate_samples
from app.diffusion_model import DiffusionModel

EBM_IMAGE_SIZE = 32
DIFFUSION_IMAGE_SIZE = 32

energy_model = EnergyModel()
energy_model.load_state_dict(torch.load("app/energy_model_weights.pth", map_location="cpu"))
energy_model.eval()

diffusion_model = DiffusionModel(num_channels=3)
diffusion_model.load_state_dict(torch.load("app/diffusion_model_weights.pth", map_location="cpu"))
diffusion_model.eval()
# The EMA network's BatchNorm running statistics are not part of its "parameters",
# so update_ema() never kept them in sync during training. Copy them over now
# from the regular network, which was updated correctly during training.
for ema_buf, buf in zip(diffusion_model.ema_network.buffers(), diffusion_model.network.buffers()):
    ema_buf.copy_(buf)

LLM_MODEL_PATH = "app/llm_finetuned"
llm_tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_PATH)
llm_model = AutoModelForCausalLM.from_pretrained(LLM_MODEL_PATH)
llm_model.eval()

RL_MODEL_PATH = "app/llm_rl_finetuned"
rl_tokenizer = AutoTokenizer.from_pretrained(RL_MODEL_PATH)
rl_model = AutoModelForCausalLM.from_pretrained(RL_MODEL_PATH)
rl_model.eval()

@app.get("/generate-ebm-image")
def generate_ebm_image():
    initial_noise = torch.rand((1, 3, EBM_IMAGE_SIZE, EBM_IMAGE_SIZE)) * 2 - 1
    generated = generate_samples(energy_model, initial_noise, steps=60, step_size=10, noise=0.005)

    image_tensor = (generated.squeeze(0) * 0.5 + 0.5).clamp(0, 1)
    image_array = (image_tensor.permute(1, 2, 0).numpy() * 255).astype("uint8")
    image = Image.fromarray(image_array, mode="RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="image/png")


@app.get("/generate-diffusion-image")
def generate_diffusion_image():
    with torch.no_grad():
        generated = diffusion_model.generate(
            num_images=1, diffusion_steps=20, image_size=DIFFUSION_IMAGE_SIZE, device="cpu"
        )

    image_tensor = (generated.squeeze(0) * 0.5 + 0.5).clamp(0, 1)
    image_array = (image_tensor.permute(1, 2, 0).numpy() * 255).astype("uint8")
    image = Image.fromarray(image_array, mode="RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="image/png")


@app.post("/generate_with_llm")
def generate_with_llm(request: TextGenerationRequest):
    inputs = llm_tokenizer(request.start_word, return_tensors="pt")
    with torch.no_grad():
        output_ids = llm_model.generate(
            **inputs,
            max_new_tokens=request.length,
            do_sample=True,
            temperature=1.0,
            pad_token_id=llm_tokenizer.eos_token_id,
        )
    generated_text = llm_tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return {"generated_text": generated_text}


@app.post("/generate_with_rl")
def generate_with_rl(request: TextGenerationRequest):
    inputs = rl_tokenizer(request.start_word, return_tensors="pt")
    with torch.no_grad():
        output_ids = rl_model.generate(
            **inputs,
            max_new_tokens=request.length,
            do_sample=True,
            temperature=1.0,
            pad_token_id=rl_tokenizer.eos_token_id,
        )
    generated_text = rl_tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return {"generated_text": generated_text}#