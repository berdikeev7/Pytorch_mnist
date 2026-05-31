from fastapi import FastAPI, File, UploadFile, HTTPException
import io
import uvicorn
from  PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms

class MNISTDataset(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
        )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(32*14*14, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    )

  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mnist_app = FastAPI()
model = MNISTDataset()
model.load_state_dict(torch.load('mnist_model.pth', map_location=device))
model.to(device)
model.eval()

transforms = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

@mnist_app.post('/predict')
async def predict_number(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=404, detail="No image")
        img = Image.open(io.BytesIO(image_data))
        image_tensor = transforms(img).unsqueeze_(0).to(device)

        with torch.no_grad():
            y_pred = model(image_tensor)
            pred = y_pred.argmax(dim=1).item()

        return{'Answer': pred}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))




if __name__ == '__main__':
    uvicorn.run(mnist_app, host='127.0.0.1', port=8041)