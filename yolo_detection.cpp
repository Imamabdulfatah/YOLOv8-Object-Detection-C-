#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <fstream>
#include <iostream>
#include <vector>

using namespace std;
using namespace cv;
using namespace cv::dnn;

class YoloDetector {
public:
    // Konstruktor untuk memuat model dan daftar kelas
    YoloDetector(const string& model_path, const string& classes_path) {
        load_classes(classes_path);
        net = readNetFromONNX(model_path);
        if (net.empty()) {
            cerr << "Error: Tidak dapat memuat model " << model_path << endl;
            exit(1);
        }
        cout << "Model AI YOLOv8 Berhasil Dimuat!" << endl;
    }

    // Fungsi utama untuk mendeteksi objek dan menggambar hasil
    void detect_and_draw(Mat& frame) {
        // Preprocessing: Ubah resolusi gambar ke 640x640 sesuai kebutuhan model YOLOv8
        Mat blob;
        blobFromImage(frame, blob, 1.0 / 255.0, Size(input_width, input_height), Scalar(), true, false);
        net.setInput(blob);

        // Jalankan Inference (Prediksi AI)
        vector<Mat> outputs;
        net.forward(outputs, net.getUnconnectedOutLayersNames());

        // Jalankan Post-processing & Gambar bounding box
        post_process(frame, outputs);
    }

private:
    Net net;
    vector<string> class_names;
    
    // Konfigurasi parameter YOLOv8
    const float conf_threshold = 0.5;
    const float nms_threshold = 0.4;
    const int input_width = 640;
    const int input_height = 640;
    const int num_classes = 80;

    // Fungsi membaca file nama kelas (coco.names)
    void load_classes(const string& classes_path) {
        ifstream ifs(classes_path);
        if (!ifs.is_open()) {
            cerr << "Error: Tidak dapat membuka file " << classes_path << endl;
            exit(1);
        }
        string line;
        while (getline(ifs, line)) {
            class_names.push_back(line);
        }
    }

    // Fungsi untuk menyaring prediksi dan menggambar kotak (Post-processing)
    void post_process(Mat& frame, const vector<Mat>& predictions) {
        vector<int> class_ids;
        vector<float> confidences;
        vector<Rect> boxes;

        // 1. Ambil output mentah dari YOLOv8
        Mat output = predictions[0];
        
        // 2. Ubah ke 2D lalu Transpose agar format data mudah diakses
        Mat output2D(output.size[1], output.size[2], CV_32F, output.ptr<float>());
        Mat detectionMat;
        transpose(output2D, detectionMat);

        float x_factor = static_cast<float>(frame.cols) / input_width;
        float y_factor = static_cast<float>(frame.rows) / input_height;
        
        // 3. Looping ke 8400 kotak prediksi
        for (int i = 0; i < detectionMat.rows; ++i) {
            float* data = detectionMat.ptr<float>(i);
            
            float confidence = 0;
            int class_id = -1;
            
            // Cari skor tertinggi dari 80 kelas objek
            for (int j = 0; j < num_classes; ++j) {
                if (data[4 + j] > confidence) {
                    confidence = data[4 + j];
                    class_id = j;
                }
            }

            // 4. Jika tingkat kepercayaan di atas threshold, ambil koordinatnya
            if (confidence > conf_threshold) {
                float cx = data[0];
                float cy = data[1];
                float w = data[2];
                float h = data[3];

                int left = int((cx - 0.5 * w) * x_factor);
                int top = int((cy - 0.5 * h) * y_factor);
                int width = int(w * x_factor);
                int height = int(h * y_factor);

                class_ids.push_back(class_id);
                confidences.push_back(confidence);
                boxes.push_back(Rect(left, top, width, height));
            }
        }

        // 5. Non-Maximum Suppression (NMS) untuk membuang kotak yang menumpuk
        vector<int> indices;
        NMSBoxes(boxes, confidences, conf_threshold, nms_threshold, indices);

        // 6. Gambar kotak hijau ke frame kamera beserta label
        for (size_t i = 0; i < indices.size(); ++i) {
            int idx = indices[i];
            Rect box = boxes[idx];

            // Pastikan kotak tidak keluar dari batas resolusi layar
            int x = max(0, box.x);
            int y = max(0, box.y);
            int w = min(box.width, frame.cols - x);
            int h = min(box.height, frame.rows - y);
            box = Rect(x, y, w, h);

            rectangle(frame, box, Scalar(0, 255, 0), 2);

            // Cetak label nama kelas dan akurasi (confidence)
            string label = class_names[class_ids[idx]] + ": " + to_string(int(confidences[idx] * 100)) + "%";
            
            int baseLine;
            Size label_size = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            rectangle(frame, Point(box.x, box.y - label_size.height - 5), Point(box.x + label_size.width, box.y), Scalar(0, 255, 0), FILLED);
            putText(frame, label, Point(box.x, box.y - 5), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0, 0, 0), 1);
        }
    }
};

int main() {
    // 1. Inisialisasi Detektor YOLOv8 dengan model dan file kelas
    YoloDetector detector("yolov8n.onnx", "coco.names");

    // 2. Membuka Kamera (Webcam)
    VideoCapture cap(0);
    if (!cap.isOpened()) {
        cerr << "Error: Tidak dapat membuka kamera!" << endl;
        return -1;
    }

    Mat frame;
    cout << "Tekan tombol 'ESC' pada keyboard untuk keluar..." << endl;
    
    // 3. Looping untuk membaca frame demi frame dari kamera
    while (true) {
        cap >> frame;
        if (frame.empty()) {
            cerr << "Peringatan: Frame kamera kosong!" << endl;
            break;
        }

        // 4. Deteksi objek dan gambar bounding box pada frame
        detector.detect_and_draw(frame);

        // 5. Tampilkan hasil deteksi ke jendela antarmuka
        imshow("YOLOv8 Object Detection C++", frame);

        // 6. Keluar dari loop jika tombol ESC ditekan
        if (waitKey(1) == 27) break;
    }

    // Bersihkan memori dan jendela
    cap.release();
    destroyAllWindows();
    return 0;
}