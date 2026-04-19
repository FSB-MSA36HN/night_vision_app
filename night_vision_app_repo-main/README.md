# Night Vision Demo

Web demo tăng sáng ảnh theo batch và xử lý video realtime side-by-side bằng:

- CLAHE-based low-light enhancement
- `Ultralytics YOLO` cho detection
- `FastAPI` cho backend
- `React + Vite + TypeScript` cho frontend

## Cấu trúc

```text
night_vision_app/
├── assets/
├── backend/
│   ├── app/
│   ├── requirements.txt
│   └── yolov8n.pt
├── frontend/
├── storage/
└── tests/
```

## Luồng xử lý

1. User upload ảnh vào `POST /api/jobs`
2. Backend lưu file vào `storage/uploads/<job_id>/original`
3. Worker đơn xử lý tuần tự:
   - ảnh: enhance -> detect -> ghi `enhanced` và `annotated`
4. Metadata được lưu ở `storage/artifacts/<job_id>/metadata.json`
5. Frontend polling `GET /api/jobs/{id}` để cập nhật trạng thái

## Chạy backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Biến môi trường:

- `ENHANCEMENT_METHOD`: mặc định `clahe-fusion`
- `CLAHE_CLIP_LIMIT`: mặc định `2.0`
- `CLAHE_TILE_GRID_SIZE`: mặc định `8`
- `CLAHE_GAMMA`: mặc định `5.0`
- `CLAHE_TOPHAT_KERNEL`: mặc định `7`
- `YOLO_WEIGHTS`: có thể là weight local hoặc tên model Ultralytics nếu môi trường có sẵn
- `YOLO_DEVICE`: ví dụ `cuda:0` hoặc `cpu`
- `YOLO_IMGSZ`: kích thước suy luận cho YOLO, mặc định `640`
- `ENHANCE_EVERY_N_FRAMES`: chỉ chạy enhancement mỗi N frame tối
- `DARK_FRAME_THRESHOLD`: ngưỡng sáng trung bình để quyết định có cần enhancement hay không

## Chạy frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend proxy `/api` về `http://localhost:8000`.

## API chính

- `GET /api/health`
- `GET /api/jobs`
- `POST /api/jobs`
- `GET /api/jobs/{id}`
- `WS /api/stream/ws`
- `GET /api/jobs/{id}/assets/original`
- `GET /api/jobs/{id}/assets/enhanced`
- `GET /api/jobs/{id}/assets/annotated`

## Kiểm thử

```bash
cd night_vision_app
python3 -m unittest discover -s tests
```

Các test hiện tại dùng fake services để xác nhận:

- pipeline ảnh tạo ra asset và metadata đúng format
- job manager xử lý queue bất đồng bộ
- batch jobs không còn kéo theo dependency tracking cho video
  
## Benchmark Gợi Ý

Benchmark nhanh trên video mẫu `854x480 @ ~25 FPS`, chạy `CLAHE enhancement + YOLOv8n + ByteTrack + annotation` trong `120` frame đầu:

- `YOLO_IMGSZ=416`, `MAX_VIDEO_WIDTH=640`, `MAX_VIDEO_HEIGHT=360`: `~64.5 FPS` compute-only, `~60.7 FPS` khi ghi video annotated
- `YOLO_IMGSZ=512`, `MAX_VIDEO_WIDTH=640`, `MAX_VIDEO_HEIGHT=360`: `~53.4 FPS`
- `YOLO_IMGSZ=640`, `MAX_VIDEO_WIDTH=854`, `MAX_VIDEO_HEIGHT=480`: `~40.9 FPS` compute-only, `~37.5 FPS` khi ghi video annotated

Cấu hình mặc định đang khuyến nghị:

- `YOLO_IMGSZ=416`
- `MAX_VIDEO_WIDTH=640`
- `MAX_VIDEO_HEIGHT=360`
- `ENHANCE_EVERY_N_FRAMES=2`
- `SAVE_ENHANCED_VIDEO=false`
- `STREAM_MAX_WIDTH=640`
- `STREAM_MAX_HEIGHT=360`
- `STREAM_JPEG_QUALITY=72`
- `STREAM_TARGET_FPS=15`
- `STREAM_ENHANCE_EVERY_N_FRAMES=1`
- `STREAM_DARK_HYSTERESIS=10`
- `STREAM_DARK_HOLD_FRAMES=12`

