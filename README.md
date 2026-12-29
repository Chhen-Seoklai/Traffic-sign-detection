# Traffic Sign Detection with YOLO11n
## Project Links
- **GitHub repository:** https://github.com/Chhen-Seoklai/Traffic-sign-detection
- **Live app:** https://traffic-sign-detection-yolo11n-ams-a-group03.streamlit.app/
- **Slide presentation:** https://www.canva.com/design/DAHegw21r7c/mJZp-MRexEyH-TlqsrKv2A/edit

Finds and names 21 kinds of traffic signs and traffic lights in images.

## Dataset
- Source: [Road signs, Roboflow 100](https://universe.roboflow.com/roboflow-100/road-signs-6ih4y) (version 1, by Wang Tianyi, CC BY 4.0)
- 2,093 images, 21 classes
- Re-split class by class: 1,465 training / 314 validation / 314 test (seed 42)

## Model
YOLO11n, pre-trained weights, up to 50 epochs, image size 640, batch 16, left-right flip off. Trained on a Colab T4 GPU.

## Results
| Measure | Validation | Test |
|---|---|---|
| Precision | 0.964 | 0.968 |
| Recall | 0.966 | 0.966 |
| mAP50 | 0.988 | 0.986 |
| mAP50-95 | 0.856 | 0.832 |

![Sample predictions](results/sample_predictions.png)
![Confusion matrix](results/confusion_matrix.png)

## Run the app
Put the trained `best.pt` next to `app.py`, then:

```
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `Traffic_Sign_YOLO11n.ipynb`: data split, training and evaluation
- `app.py`: Streamlit demo
- `best.pt`: trained model
- `results/`: plots and sample predictions

## Limits
The signs appear to be Indonesian; the model was not tested on Cambodian signs. Small or distant objects can be missed. Signs outside the 21 classes may be missed or given the wrong name.