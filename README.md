# YOLOv8 Object Detection in C++

Proyek ini adalah implementasi sistem deteksi objek secara *real-time* menggunakan **YOLOv8** dan **OpenCV C++**. Kode ini membaca model YOLOv8 (format ONNX) untuk mendeteksi objek dari kamera web (*webcam*), lalu menggambar *bounding box* beserta label kelas objek dan persentase keyakinan (confidence) menggunakan antarmuka OpenCV.

## 🚀 Fitur
- **Real-Time Detection**: Membaca *frame* kamera (*webcam*) secara langsung.
- **Penerapan OOP**: Kode terstruktur rapi dengan pendekatan *Object-Oriented Programming* (`YoloDetector` class).
- **OpenCV DNN**: Menggunakan modul *Deep Neural Network* (DNN) bawaan OpenCV, sehingga tidak memerlukan framework tambahan yang berat.
- **Ringan & Cepat**: Menggunakan model YOLOv8 versi Nano (`yolov8n`).

## 📸 Demo / Tangkapan Layar (Visual Studio Code & MSYS2)
Berikut adalah hasil deteksi dari program yang dijalankan (menampilkan tampilan antarmuka hasil deteksi):

![Demo Aplikasi](yolov8n_c++runtime.PNG)

## 🛠️ Lingkungan Pengembangan (Prerequisites)
Proyek ini dikembangkan dan dijalankan pada OS Windows menggunakan **Visual Studio Code** dan **MSYS2 (MinGW-w64)**. Untuk meng-compile dan menjalankan proyek ini, Anda memerlukan:
1. **MSYS2 / MinGW-w64**: Menyediakan *compiler* `g++` untuk C++.
2. **Visual Studio Code**: Sebagai *Code Editor* utama (disarankan menggunakan ekstensi *C/C++* dari Microsoft).
3. **OpenCV C++ (Versi 4.x ke atas)**: Pastikan modul `dnn`, `core`, `highgui`, `imgproc`, dan `videoio` tersedia.
4. **Model YOLOv8 ONNX**: File `yolov8n.onnx`.

## ⚙️ Cara Penggunaan (Visual Studio Code Terminal)
1. **Buka folder proyek ini di Visual Studio Code.**
2. Pastikan file model `yolov8n.onnx` dan file kelas `coco.names` berada di dalam direktori proyek.
3. Buka **Terminal** di VS Code (`Ctrl` + `~`). Pastikan terminal Anda mengarah ke *environment* MSYS2 (misalnya `bash` dari MSYS2) atau Command Prompt biasa asalkan path `g++` MSYS2 Anda sudah terdaftar di Environment Variables Windows.
4. Lakukan **Kompilasi** (Compile). Contoh perintah kompilasi menggunakan MSYS2/MinGW `g++`:
   ```bash
   g++ yolo_detection.cpp -o yolo_detection.exe -I"path_to_msys2/mingw64/include/opencv4" -L"path_to_msys2/mingw64/lib" -lopencv_core -lopencv_highgui -lopencv_imgproc -lopencv_dnn -lopencv_videoio
   ```
   *(Catatan: Sesuaikan `path_to_msys2` dengan lokasi instalasi MSYS2 OpenCV Anda, atau cukup `g++ yolo_detection.cpp -o yolo_detection.exe -lopencv_core ...` jika sudah dikonfigurasi global).*
5. **Jalankan Aplikasi** melalui terminal VS Code:
   ```bash
   ./yolo_detection.exe
   ```
6. Jendela hasil kamera akan muncul. Untuk keluar dari program, klik jendela videonya lalu tekan tombol **ESC** di *keyboard*.

## 📂 Tentang Repositori Ini
Repositori ini berisi *source code* program `yolo_detection.cpp`. File konfigurasi seperti `.gitignore` disertakan agar tidak mem-push *file* library DLL atau EXE hasil *compile* ke GitHub secara tidak sengaja demi menjaga ukuran *repo* tetap ringan.
