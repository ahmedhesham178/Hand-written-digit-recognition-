\# Handwritten Digit Recognition 



This project is part of the \*\*Code Alpha\*\* internship tasks (Task 3). It implements a Convolutional Neural Network (CNN) to recognize handwritten digits from 0 to 9 using the MNIST dataset. The project also features a modern, user-friendly Graphical User Interface (GUI) for real-time digit drawing and prediction.



\## 🚀 Features

\* \*\*Deep Learning Model:\*\* A custom CNN architecture trained on the MNIST dataset, achieving high accuracy.

\* \*\*Interactive GUI:\*\* Built with `customtkinter`, allowing users to draw digits on a canvas and get real-time predictions.

\* \*\*Smart Preprocessing:\*\* The GUI automatically extracts the bounding box of the drawn digit, crops it, and resizes it to match the MNIST training data format (centered in a 28x28 pixel grid), ensuring highly accurate predictions.

\* \*\*Model Evaluation:\*\* Includes a standalone script to evaluate the model's performance on the test set using a Confusion Matrix.



\## 📁 Project Structure

\* `train.py`: The script used to load the MNIST dataset, build the CNN, train the model, and save it as `digit\_recognition\_model.h5`.

\* `Gui.py`: The main application script containing the interactive drawing canvas and prediction logic.

\* `plot\_results.py`: A script that loads the trained model, evaluates it against the MNIST test set, and visualizes the results using a Seaborn Confusion Matrix.

\* `digit\_recognition\_model.h5`: The pre-trained weights of the CNN model.



\## 🛠️ Technologies Used

\* \*\*Python 3.x\*\*

\* \*\*TensorFlow / Keras\*\* (for building and training the CNN)

\* \*\*NumPy\*\* (for array manipulations)

\* \*\*CustomTkinter \& Tkinter\*\* (for the dark-themed UI)

\* \*\*Pillow (PIL)\*\* (for image processing and handling canvas drawings)

\* \*\*Matplotlib \& Seaborn\*\* (for performance visualization)



\## 🏃‍♂️ How to Run



1\. Clone this repository:

```bash

&#x20;  git clone \[https://github.com/ahmedhesham178/Hand-written-digit-recognition-.git](https://github.com/ahmedhesham178/Hand-written-digit-recognition-.git)

&#x20;  cd Hand-written-digit-recognition-

