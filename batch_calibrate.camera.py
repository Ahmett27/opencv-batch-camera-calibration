import cv2
import numpy as np
import glob
import os

# =========================
# AYARLAR
# =========================
BASE_DIR = "/home/ahmet/camera_calibration/calibrate_img"                  # 1.0, 1.2, ... klasörlerinin bulunduğu ana klasör
CHECKERBOARD = (8, 6)           # iç köşe sayısı
SQUARE_SIZE = 30.0              # mm
OUTPUT_DIR = "calibration_results"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_numeric_folders(base_dir):
    folders = []
    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name)
        if os.path.isdir(path):
            try:
                numeric_value = float(name)
                folders.append((numeric_value, name))
            except ValueError:
                continue
    folders.sort(key=lambda x: x[0])
    return folders


def calibrate_folder(folder_path, folder_name):
    print(f"\n========== {folder_name} klasörü işleniyor ==========")

    objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE

    objpoints = []
    imgpoints = []

    images = sorted(glob.glob(os.path.join(folder_path, "*.png")))
    images += sorted(glob.glob(os.path.join(folder_path, "*.jpg")))
    images += sorted(glob.glob(os.path.join(folder_path, "*.jpeg")))

    print("Toplam görüntü:", len(images))

    if len(images) == 0:
        print(f"Uyarı: {folder_name} klasöründe görüntü yok, atlanıyor.")
        return

    image_size = None

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001
    )

    for fname in images:
        img = cv2.imread(fname)

        if img is None:
            print(f"Görüntü okunamadı: {fname}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = gray.shape[::-1]

        found = False
        corners2 = None

        if hasattr(cv2, "findChessboardCornersSB"):
            found, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD)
            if found:
                corners2 = corners
        else:
            found, corners = cv2.findChessboardCorners(
                gray,
                CHECKERBOARD,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            if found:
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        if found and corners2 is not None:
            objpoints.append(objp)
            imgpoints.append(corners2)
            print(f"Köşe bulundu: {os.path.basename(fname)}")
        else:
            print(f"Köşe bulunamadı: {os.path.basename(fname)}")

    if len(objpoints) == 0:
        print(f"Hata: {folder_name} klasöründe hiçbir görüntüde köşe bulunamadı.")
        return

    if len(objpoints) < 5:
        print(f"Uyarı: {folder_name} için geçerli görüntü sayısı az ({len(objpoints)}).")

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    total_error = 0.0
    for i in range(len(objpoints)):
        imgpoints2, _ = cv2.projectPoints(
            objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs
        )
        error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
        total_error += error

    mean_error = total_error / len(objpoints)

    safe_name = folder_name.replace(".", "_")

    npz_file = os.path.join(OUTPUT_DIR, f"camera_calibration_{safe_name}.npz")
    txt_file = os.path.join(OUTPUT_DIR, f"camera_calibration_{safe_name}.txt")

    np.savez(
        npz_file,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        rvecs=np.array(rvecs, dtype=object),
        tvecs=np.array(tvecs, dtype=object),
        rms=ret,
        mean_error=mean_error,
        checkerboard=np.array(CHECKERBOARD),
        square_size=SQUARE_SIZE,
        image_size=np.array(image_size),
        folder_name=folder_name
    )

    with open(txt_file, "w", encoding="utf-8") as f:
        f.write(f"Klasör: {folder_name}\n")
        f.write(f"Toplam görüntü: {len(images)}\n")
        f.write(f"Geçerli görüntü: {len(objpoints)}\n")
        f.write(f"Checkerboard: {CHECKERBOARD}\n")
        f.write(f"Square size: {SQUARE_SIZE} mm\n")
        f.write(f"Image size: {image_size}\n")
        f.write(f"RMS Error: {ret}\n")
        f.write(f"Reprojection Error: {mean_error}\n\n")

        f.write("Camera Matrix:\n")
        f.write(str(camera_matrix))
        f.write("\n\nDistortion Coefficients:\n")
        f.write(str(dist_coeffs))

    print(f"\n{folder_name} için kalibrasyon tamamlandı.")
    print("RMS Error:", ret)
    print("Reprojection Error:", mean_error)
    print("NPZ kaydedildi:", npz_file)
    print("TXT kaydedildi:", txt_file)


def main():
    folders = get_numeric_folders(BASE_DIR)

    if not folders:
        print("Sayısal isimli klasör bulunamadı.")
        return

    print("Bulunan klasörler:")
    for _, name in folders:
        print("-", name)

    for _, folder_name in folders:
        folder_path = os.path.join(BASE_DIR, folder_name)
        calibrate_folder(folder_path, folder_name)

    print("\nTüm klasörler işlendi.")


if __name__ == "__main__":
    main()
