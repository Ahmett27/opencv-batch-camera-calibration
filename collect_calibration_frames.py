import cv2
import os
import time

# =========================
# AYARLAR
# =========================
RTSP_URL = "rtsp://USERNAME:PASSWORD@IP_ADDRESS:PORT/path"
CHESSBOARD_SIZE = (8, 6)   # iç köşe sayısı
SAVE_DIR = "10.0"
MAX_SAVED = 30          # kaç görüntü toplanacak
SAVE_INTERVAL = 0.5        # saniye, çok benzer frameleri azaltmak için

os.makedirs(SAVE_DIR, exist_ok=True)

def main():
    cap = cv2.VideoCapture(RTSP_URL)

    if not cap.isOpened():
        print("Hata: Kamera açılamadı.")
        return

    print("Kamera açıldı.")
    print("Pencere açılmayacak; checkerboard bulunduğunda otomatik kayıt yapılacak.")
    print(f"Hedef kayıt sayısı: {MAX_SAVED}")

    saved_count = 0
    frame_count = 0
    last_save_time = 0

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    while saved_count < MAX_SAVED:
        ret, frame = cap.read()
        if not ret:
            print("Frame okunamadı.")
            break

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        found, corners = cv2.findChessboardCorners(
            gray,
            CHESSBOARD_SIZE,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        if found:
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

            now = time.time()
            if now - last_save_time >= SAVE_INTERVAL:
                filename = os.path.join(SAVE_DIR, f"frame_{saved_count:03d}.png")
                cv2.imwrite(filename, frame)
                saved_count += 1
                last_save_time = now
                print(f"[{saved_count}/{MAX_SAVED}] Kaydedildi: {filename}")
            else:
                print(f"Checkerboard bulundu ama bekleme süresi dolmadı. Frame: {frame_count}")
        else:
            if frame_count % 30 == 0:
                print(f"Checkerboard bulunamadı. Frame: {frame_count}")

    cap.release()
    print(f"Toplam kaydedilen frame sayısı: {saved_count}")

if __name__ == "__main__":
    main()
