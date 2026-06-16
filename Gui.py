import customtkinter as ctk
import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
import tensorflow as tf

# 1. إعدادات الشكل (Theme)
ctk.set_appearance_mode("Dark") 
ctk.set_default_color_theme("blue")

# 2. تحميل الموديل (لازم يكون ملف .h5 في نفس الفولدر)
try:
    model = tf.keras.models.load_model("digit_recognition_model.h5")
    print("Model loaded successfully!")
except:
    print("Error: Could not load 'digit_recognition_model.h5'. Make sure you ran train.py first.")

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Handwritten Digit Recognition")
        self.geometry("400x550")
        
        # Canvas settings
        self.canvas_width = 300
        self.canvas_height = 300
        self.bg_color = "black"
        self.paint_color = "white"
        
        # منطقة الرسم (بنستخدم Canvas العادي عشان أسرع في الرسم)
        self.canvas = tk.Canvas(self, width=self.canvas_width, height=self.canvas_height, 
                                bg=self.bg_color, highlightthickness=0)
        self.canvas.pack(pady=20)
        self.canvas.bind("<B1-Motion>", self.paint)
        
        # صورة في الذاكرة عشان نبعتها للموديل
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), self.bg_color)
        self.draw = ImageDraw.Draw(self.image)
        
        # الزراير (بالشكل الجديد)
        self.btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.btn_frame.pack(pady=10)
        
        self.btn_predict = ctk.CTkButton(self.btn_frame, text="Predict", command=self.predict_digit, 
                                         fg_color="green", hover_color="darkgreen", width=100)
        self.btn_predict.pack(side="left", padx=10)
        
        self.btn_clear = ctk.CTkButton(self.btn_frame, text="Clear", command=self.clear_canvas, 
                                       fg_color="red", hover_color="darkred", width=100)
        self.btn_clear.pack(side="left", padx=10)
        
        # مكان ظهور النتيجة
        self.label_result = ctk.CTkLabel(self, text="Draw a digit...", font=("Arial", 24))
        self.label_result.pack(pady=20)

    def paint(self, event):
        x1, y1 = (event.x - 10), (event.y - 10)
        x2, y2 = (event.x + 10), (event.y + 10)
        # ارسم على الشاشة
        self.canvas.create_oval(x1, y1, x2, y2, fill=self.paint_color, outline=self.paint_color)
        # ارسم في الذاكرة
        self.draw.ellipse([x1, y1, x2, y2], fill=self.paint_color, outline=self.paint_color)

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), self.bg_color)
        self.draw = ImageDraw.Draw(self.image)
        self.label_result.configure(text="Draw a digit...") # لاحظ هنا استخدمنا configure

    def predict_digit(self):
        # 1. هات حدود الرسمة (Bounding Box)
        # بنشوف فين أول نقطة بيضاء وآخر نقطة عشان نقص حواليها
        coords = self.image.getbbox()
        
        if coords is None:
            self.label_result.configure(text="Please draw something first!")
            return

        # 2. قص الصورة على قد الرقم بالظبط
        img_cropped = self.image.crop(coords)
        
        # 3. عمل صورة جديدة سوداء مقاس 28x28
        new_img = Image.new("L", (28, 28), "black")
        
        # 4. تغيير حجم الرسمة لـ 20x20 (عشان نسيب هوامش زي داتا التدريب الأصلية)
        # بنحافظ على الـ Aspect Ratio عشان الرقم ميمطش
        width, height = img_cropped.size
        if width > height:
            ratio = 20.0 / width
            new_height = int(height * ratio)
            img_resized = img_cropped.resize((20, new_height))
        else:
            ratio = 20.0 / height
            new_width = int(width * ratio)
            img_resized = img_cropped.resize((new_width, 20))
            
        # 5. لصق الرقم المصغر في نص الصورة الـ 28x28
        width_r, height_r = img_resized.size
        paste_x = (28 - width_r) // 2
        paste_y = (28 - height_r) // 2
        new_img.paste(img_resized, (paste_x, paste_y))
        
        # 6. التجهيز النهائي للموديل
        img_array = np.array(new_img)
        img_array = img_array.astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        img_array = np.expand_dims(img_array, axis=-1)
        
        # 7. التوقع
        prediction = model.predict(img_array)
        digit = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        self.label_result.configure(text=f"Prediction: {digit}\n({confidence:.1f}%)")

if __name__ == "__main__":
    app = App()
    app.mainloop()