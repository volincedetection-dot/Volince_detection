import os
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import torch
import torchvision.transforms as transforms
import timm
from torch import nn
import threading


st.set_page_config(page_title="Violence Detection System", layout="wide")
st.markdown(
    """
    <h1 style='text-align:center; color:#d32f2f;'>Violence Detection System</h1>
    <p style='text-align:center; font-size:18px; color:#444;'>
    This system uses <b>Vision Transformer (ViT) + LSTM</b> trained on real-life violence datasets to detect violent behavior in real-time.<br>
    When violence is detected, an automatic alarm is triggered.
    </p><hr style="border: 1px solid #ccc; margin: 15px 0;">
    """,
    unsafe_allow_html=True,
)


MODEL_PATH = "best_vit_lstm.pt"
ALERT_SOUND = "alert.wav"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ViT_LSTM_Classifier(nn.Module):
    def __init__(self, vit_name="vit_tiny_patch16_224", lstm_hidden=256, lstm_layers=1, num_classes=2, dropout=0.3):
        super().__init__()
        self.vit = timm.create_model(vit_name, pretrained=False, num_classes=0)
        self.feat_dim = getattr(self.vit, "num_features", 192)
        self.lstm = nn.LSTM(input_size=self.feat_dim, hidden_size=lstm_hidden,
                            num_layers=lstm_layers, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.vit(x)
        feats = feats.view(B, T, -1)
        out, _ = self.lstm(feats)
        last = out[:, -1, :]
        logits = self.classifier(last)
        return logits


# Try to load the model safely; if missing, run in demo mode (no predictions)
model_instance = None
try:
    model_instance = ViT_LSTM_Classifier().to(device)
    if os.path.exists(MODEL_PATH):
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model_instance.load_state_dict(state_dict, strict=False)
        model_instance.eval()
    else:
        st.warning(f"Model file not found: {MODEL_PATH} — running in demo mode (no predictions).")
        model_instance = None
except Exception as e:
    st.error(f"Error loading model: {e}")
    model_instance = None


# Transforms
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

SEQ_LEN = 8

# Sound setup (guarded)
sound = None
try:
    import pygame

    try:
        pygame.mixer.init()
        if os.path.exists(ALERT_SOUND):
            sound = pygame.mixer.Sound(ALERT_SOUND)
        else:
            sound = None
    except Exception:
        sound = None
except Exception:
    sound = None

alert_lock = threading.Lock()

def play_alert():
    with alert_lock:
        if sound is not None:
            try:
                sound.play()
            except Exception:
                pass

def stop_alert():
    with alert_lock:
        if sound is not None:
            try:
                sound.stop()
            except Exception:
                pass


st.sidebar.header("Control Panel")
st.sidebar.info(
    """
**Violent:** aggressive or harmful behavior detected → alarm triggered 🔔
**Non-Violent:** normal behavior → system stays in monitoring mode
"""
)


class VideoTransformer(VideoTransformerBase):
    def __init__(self):
        self.frames_buffer = []
        self.alert_playing = False

    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        try:
            tensor_frame = transform(img_rgb)
        except Exception:
            tensor_frame = torch.zeros(3, 224, 224)

        # keep frames on CPU to avoid unnecessary GPU allocations
        self.frames_buffer.append(tensor_frame.cpu())
        if len(self.frames_buffer) > SEQ_LEN:
            self.frames_buffer.pop(0)

        pred = 0
        if model_instance is not None and len(self.frames_buffer) == SEQ_LEN:
            clip = torch.stack(self.frames_buffer).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model_instance(clip)
                pred = int(torch.argmax(output, dim=1).item())

        label = "Violent" if pred == 1 else "Non-Violent"
        color = (255, 0, 0) if pred == 1 else (0, 255, 0)
        cv2.putText(img_rgb, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        if pred == 1 and not self.alert_playing:
            if sound is not None:
                threading.Thread(target=play_alert, daemon=True).start()
            self.alert_playing = True
        elif pred == 0 and self.alert_playing:
            if sound is not None:
                stop_alert()
            self.alert_playing = False

        return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)


webrtc_streamer(
    key="violence-detect",
    video_transformer_factory=VideoTransformer,
    media_stream_constraints={"video": True, "audio": False},
)
 
