# Báo cáo Day 18

Mã số: 2A202604039
Link fork GitHub: https://github.com/qchung2124/K5-L2L3-Lab-Day18-HoangQuocChung-2A202604039-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (Tesla T4 GPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả xuất nhãn từ lệnh `labels` ghi nhận tập test có 92 car, 24 person (giữ nguyên 106, chỉnh 9, thêm 1, xóa 28 box) và tập train có 122 car, 14 person (giữ nguyên 122, chỉnh 10, thêm 4, xóa 45 box). Lỗi phổ biến nhất ở nhãn gán sẵn của YOLO26x là nhận diện nhầm người đang điều khiển xe máy, xe đạp thành lớp `person`, bên cạnh một số box xe buýt hoặc vật thể quá nhỏ dưới 12x12 pixel ở xa cần loại bỏ. Trường hợp khó quyết định nhất khi rà nhãn là các xe đỗ nối đuôi nhau, bị che khuất một phần hoặc bị cắt ngang ở mép khung hình như trên ảnh `r028` và `r020`, đòi hỏi phải căn khung box thật sát phần thân xe còn nhìn thấy.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 60.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.9 | 67.2 | 26.5 | 78.5 |
| synth_only | 35.2 | 44.6 | 25.9 | 95.5 |

Mô hình `synth_only` đạt 95.5 AP50 trên tập ảnh mô phỏng nhưng giảm sâu xuống 35.2 AP50 trên tập ảnh thật, tạo ra khoảng cách domain gap lên tới 60.3 điểm. Quan sát tệp `synth_only_misses.jpg`, ở ảnh `r028` mô hình bỏ sót toàn bộ người đi bộ dưới bóng râm cây và chiếc xe bán tải trắng bị cắt một phần ở mép phải, còn ở ảnh `r020` mô hình bỏ sót xe van trắng cùng xe tải thùng ở phía xa. Sự khác biệt rõ rệt giữa hai miền dữ liệu nằm ở điều kiện ánh sáng thực tế có bóng râm gắt dưới tán cây, phản chiếu kính lái và các góc khuất phức tạp hơn nhiều so với cảnh render đồng đều, tách bạch trong môi trường mô phỏng CARLA.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trong các thử nghiệm, dữ liệu mô phỏng được lấy mẫu ngẫu nhiên từ kho 448 ảnh CARLA có sẵn mà không dùng danh sách loại trừ thủ công. Ở `thu1`, giả thuyết trộn thêm 200 ảnh mô phỏng vào 30 ảnh thật sẽ bổ sung đặc trưng hình học cho mô hình; kết quả AP50 thật tăng từ 46.9 lên 54.8 nên giữ mức 200 ảnh này làm mốc. Ở `thu2`, giảm số lượng ảnh mô phỏng xuống 100 để kiểm tra tỉ lệ trộn thấp hơn thì AP50 thật giảm về 52.4, cho thấy 100 ảnh chưa đủ đa dạng nên quay lại mức 200 ảnh. Ở `thu3`, giữ 200 ảnh mô phỏng và bật augmentation đơn giản (`fliplr`, `hsv_s`, `hsv_v`, `scale`) giúp mô hình thích nghi tốt với vùng bóng râm và vật thể nhỏ, đưa AP50 thật đạt đỉnh 56.5. Ở `thu4`, thử kết hợp augmentation nâng cao (`style: "fda"` và `paste_person: 2` với `copies: 1`) làm tổng ảnh mô phỏng tăng gấp đôi lên 400 (`30+200+200`), khiến dữ liệu thật bị loãng trong 400 bước huấn luyện nên AP50 thật giảm xuống 53.0. Quan sát `thu3_batch.jpg` và `thu4_augmented.jpg`, các khung box sau biến đổi hình học và chuyển tông màu đều bám sát vật thể, tuy nhiên một số mẫu người dán thêm trong `thu4` có viền sáng chưa hòa nhập tự nhiên với nền đường.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.9 | 67.2 | 26.5 | 54.3 | 76.8 | 78.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 35.2 | 44.6 | 25.9 | 29.3 | 81.0 | 95.5 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 56.5 | 76.2 | 36.7 | 62.1 | 74.2 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 54.8 | 75.9 | 33.6 | 57.8 | 75.3 | 99.8 |
| thu4 | 30+200+200 | 400 | 480 | 10 | 53.0 | 73.3 | 32.8 | 57.8 | 74.4 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 52.4 | 74.1 | 30.7 | 60.3 | 80.5 | 100.0 |

Cấu hình được chọn là `thu3` với AP50 thật đạt 56.5 điểm, vượt 9.6 điểm so với baseline `real_only` (46.9 điểm), cải thiện đồng đều cả lớp `car` (+9.0 điểm) lẫn lớp `person` (+10.2 điểm). Một giới hạn của quy trình này là việc lựa chọn cấu hình tối ưu lặp đi lặp lại trên cùng một tập 24 ảnh `test_real` cố định dễ gây ra hiện tượng quá khớp (overfitting) vào tập kiểm thử nhỏ này, do đó độ chính xác thực tế khi triển khai trên dữ liệu giao thông mới ngoài thực địa có thể thấp hơn con số đánh giá hiện tại.