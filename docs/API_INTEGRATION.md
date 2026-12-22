# Hướng dẫn tích hợp AI Microservice vào Frontend (FE) & Backend (BE)

Hệ thống AI chạy độc lập dưới dạng **FastAPI HTTP/MJPEG Microservice** (mặc định port `8010`, đã bật sẵn **CORS** cho mọi origin FE). FE/BE chỉ cần gọi REST API + nhúng stream MJPEG, không cần phụ thuộc PyTorch.

---

## 1. Cài đặt & Khởi chạy AI Server (4 lệnh)

```bash
git clone https://github.com/cat1454/causal-edge-live-caption.git
cd causal-edge-live-caption
pip install -r requirements.txt

# Tải bộ trọng số demo web gốc từ Google Drive (tự kiểm SHA-256)
python -m scripts.download_weights --preset legacy-live

# Chạy AI service (không tự mở video mẫu, sẵn sàng nhận lệnh từ FE/BE)
python -m scripts.run_pt_live_demo --host 0.0.0.0 --port 8010 --auto-start ""
```

> **Lưu ý phần cứng:** Khuyến nghị GPU NVIDIA ≥ 4 GB VRAM (thực tế chạy 8 người đồng thời chỉ tốn **`1.28 GB VRAM`**). Swagger UI tương tác có sẵn tại `http://<AI_HOST>:8010/docs`.

---

## 2. Danh sách API Endpoints (`http://<AI_HOST>:8010`)

| Endpoint | Method | Tham số | Chức năng |
|---|---|---|---|
| `/api/health` | `GET` | — | Kiểm tra AI server sống, GPU/CPU, trạng thái model `c1_person_gpt2` |
| `/api/upload` | `POST` | `file` (`multipart/form-data`) | Upload video `.mp4/.avi/.mkv` → trả `{"ok": true, "path": "..."}` |
| `/api/start` | `POST` | `path` (file cục bộ, `rtsp://...`, `http://...`, hoặc `"0"` cho webcam), `tau` (mặc định `0.46`) | Bắt đầu phân tích nguồn video / camera live |
| `/api/state` | `GET` | — | Lấy trạng thái thời gian thực (caption toàn cảnh, từng người + bbox + action + caption, bảng sự kiện, độ trễ & VRAM) |
| `/stream.mjpeg` | `GET` | — | Luồng video live đã vẽ sẵn bounding box + Track ID + HUD |
| `/api/tau` | `POST` | `tau` (`0.20` – `0.90`) | Chỉnh ngưỡng lọc độ tự tin `τ` ngay khi đang chạy |
| `/api/stop` | `POST` | — | Dừng phân tích nguồn hiện tại |
| `/api/videos` | `GET` | — | Liệt kê video demo & video đã upload |

---

## 3. Cấu trúc JSON trả về từ `GET /api/state`

```json
{
  "running": true,
  "video": "cafe_camera_03.mp4",
  "timestamp_sec": 12.4,
  "duration_sec": 60.0,
  "action_thresh": 0.46,
  "scene_caption": "People are sitting and standing inside a cafe near a counter.",
  "scene_history": [
    {"t": 12.0, "caption": "People are sitting and standing inside a cafe near a counter."}
  ],
  "people": [
    {
      "track_id": 3,
      "box": [412.5, 188.0, 520.2, 460.8],
      "clothing": "dark",
      "action": "person_sits_down",
      "action_conf": 0.84,
      "role": "seated_customer",
      "carry": ["cup"],
      "caption": "A person in a dark shirt sits at a table holding a cup.",
      "clarity": "high"
    }
  ],
  "event_table": [
    {
      "track_id": 3,
      "start_sec": 2.0,
      "end_sec": 12.0,
      "caption": "Person #3 in dark shirt sits at a table holding a cup."
    }
  ],
  "coco_objects": ["cup", "chair", "bottle"],
  "latency": {
    "det_ms": 18.4,
    "clip_ms": 22.1,
    "r123_ms": 4.2,
    "c1p_ms": 160.5,
    "c1_ms": 14.0,
    "vram_gb": 1.28
  }
}
```

---

## 4. Ví dụ tích hợp nhanh (FE React / JS & BE cURL)

### Frontend (React / Vite / Next.js)
```jsx
const AI_BASE = "http://localhost:8010";

// 1. Upload video từ input file và chạy ngay
async function uploadAndStart(file, tau = 0.51) {
  const form = new FormData();
  form.append("file", file);
  const up = await fetch(`${AI_BASE}/api/upload`, { method: "POST", body: form }).then(r => r.json());
  if (!up.ok) throw new Error("Upload failed");
  return fetch(`${AI_BASE}/api/start?path=${encodeURIComponent(up.path)}&tau=${tau}`, { method: "POST" }).then(r => r.json());
}

// 2. Hoặc chạy trực tiếp từ camera RTSP / Webcam ("0")
async function startRtsp(rtspUrl = "rtsp://user:pass@192.168.1.10:554/stream1") {
  return fetch(`${AI_BASE}/api/start?path=${encodeURIComponent(rtspUrl)}&tau=0.51`, { method: "POST" }).then(r => r.json());
}

// 3. Poll trạng thái mỗi 500ms & nhúng live stream
// <img src={`${AI_BASE}/stream.mjpeg`} alt="Live AI CCTV" />
setInterval(async () => {
  const state = await fetch(`${AI_BASE}/api/state`).then(r => r.json());
  console.log(state.people, state.event_table);
}, 500);
```

### Backend (cURL / Node.js / Spring / Go)
```bash
# Kiểm tra sức khỏe AI server
curl http://localhost:8010/api/health

# Upload video từ BE
curl -F "file=@sample.mp4" http://localhost:8010/api/upload

# Bắt đầu phân tích camera RTSP
curl -X POST "http://localhost:8010/api/start?path=rtsp%3A%2F%2F192.168.1.10%3A554%2Fstream1&tau=0.51"

# Lấy kết quả JSON để lưu DB / đẩy WebSocket về FE
curl http://localhost:8010/api/state

# Dừng luồng
curl -X POST http://localhost:8010/api/stop
```
