# การจำแนกประเภทข้อมูลการใช้ไฟฟ้าด้วย Decision Tree (Household Power Consumption Classification)
## 1. ข้อมูลนำเข้า (Dataset)
* **แหล่งที่มา:** [Household Electric Power Consumption (Kaggle)](https://kaggle.com)
* **ตัวแปรต้น (Features):** `Voltage`, `Sub_metering_1` (ห้องครัว), `Sub_metering_2` (ห้องซักรีด), `Sub_metering_3` (เครื่องทำน้ำอุ่น/แอร์)
* **ตัวแปรเป้าหมาย (Target - `Usage_Level`):** แบ่งระดับพฤติกรรมการใช้ไฟฟ้าจากค่า `Global_active_power` ออกเป็น 3 กลุ่ม (Multi-class Classification):
  * `0 (Low)`: ใช้ไฟต่ำ (< 1.0 kW)
  * `1 (Medium)`: ใช้ไฟปานกลาง (1.0 - 2.5 kW)
  * `2 (High)`: ใช้ไฟสูง (> 2.5 kW)

## 2. ผังงานขั้นตอนการทำงาน (Flowchart)

```mermaid
flowchart TD
    A([เริ่มต้น: Start]) --> B[/นำเข้าชุดข้อมูล Household Electric Power Consumption/]
    B --> C[ทำความสะอาดข้อมูล: แทนที่ '?' ด้วย NaN และลบค่าว่าง]
    C --> D[แปลงชนิดข้อมูลตัวเลขเป็น Float]
    D --> E[สร้างตัวแปรเป้าหมาย Usage_Level: Low, Medium, High]
    E --> F[เลือก Features: Voltage, Sub_metering_1, 2, 3]
    F --> G[แบ่งข้อมูล Train 80% และ Test 20%]
    G --> H[สร้างและสอนโมเดล Decision Tree max_depth=3]
    H --> I[ทำนายผลข้อมูล Test และประเมินผล Accuracy, F1-score]
    I --> J[/แสดงผล Confusion Matrix และกราฟ Decision Tree/]
    J --> K([สิ้นสุด: End])
```

## 3. วิธีการใช้งาน (How to Run)
1. ติดตั้งไลบรารีที่จำเป็น:
   ```bash
   pip install pandas numpy matplotlib scikit-learn
   ```
2. ดาวน์โหลดไฟล์ `household_power_consumption.txt` จาก Kaggle มาวางไว้ในโฟลเดอร์เดียวกับโค้ด
3. รันโปรแกรมด้วยคำสั่ง:
   ```bash
   python decision_tree.py.py
   ```

## 4. สรุปผลการทดลอง (Evaluation Results)
จากการทดสอบโมเดลด้วยข้อมูล Test จำนวน **409,856 แถว** ได้ค่าความแม่นยำรวม (**Accuracy**) อยู่ที่ **87% (0.87)**

| ระดับการใช้ไฟฟ้า (Class) | Precision | Recall | F1-score | จำนวนข้อมูลทดสอบ (Support) |
| :--- | :---: | :---: | :---: | :---: |
| **Low** (< 1.0 kW) | 0.88 | 1.00 | 0.93 | 232,326 |
| **Medium** (1.0 - 2.5 kW) | 0.85 | 0.76 | 0.80 | 137,899 |
| **High** (> 2.5 kW) | 0.88 | 0.49 | 0.63 | 39,631 |
| **Accuracy รวม** | | | **0.87** | **409,856** |

### กราฟผลลัพธ์
* **Confusion Matrix:** ![Confusion Matrix](confusion_matrix.png)
* **Decision Tree:** ![Decision Tree](decision_tree.png)

## 5. วิเคราะห์และอภิปรายผลการทดลอง
* **ประสิทธิภาพของแบบจำลอง:** โมเดลสามารถจำแนกพฤติกรรมการใช้ไฟฟ้าได้แม่นยำถึง 87% โดยเฉพาะกลุ่ม **Low** ที่ทำนายได้แม่นยำมาก (F1-score = 0.93) เนื่องจากปริมาณการใช้ไฟพื้นฐานในบ้านมีความสม่ำเสมอ
* **ข้อจำกัดของวิธีการ:** กลุ่ม **High** (ใช้ไฟสูง) มีค่า Recall อยู่ที่ 0.49 เนื่องจากข้อมูลมีความไม่สมดุล (Imbalanced Data) เพราะช่วงเวลาที่ใช้ไฟหนักมีจำนวนน้อยกว่าช่วงปกติมาก รวมถึงการจำกัดความลึกของต้นไม้ไว้ที่ 3 ชั้น (`max_depth=3`) เพื่อป้องกันปัญหา Overfitting และให้อ่านโครงสร้างต้นไม้ได้ง่าย
* **แนวทางการประยุกต์ใช้งาน:** สามารถนำโมเดลไปพัฒนาระบบแจ้งเตือนการใช้ไฟฟ้าเกินพิกัดในสมาร์ทโฮม (Smart Home) หรือช่วยวางแผนบริหารจัดการโหลดไฟฟ้าในช่วงเวลาเร่งด่วนได้
