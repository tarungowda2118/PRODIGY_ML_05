import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input, decode_predictions
from tensorflow.keras.preprocessing.image import load_img, img_to_array


IMAGE_PATH = r"C:\Users\tarun\Downloads\Images\Pineapple.jpg"

print(" Analyzing your image with ResNet50...")

img = load_img(IMAGE_PATH, target_size=(224, 224))
plt.figure(figsize=(8, 6))
plt.imshow(img)
plt.title("Your Image - Analysis Starting")
plt.axis('off')
plt.show()

# Preprocess for ResNet50
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, 0)
img_array = preprocess_input(img_array)

# Load ResNet50
model = ResNet50(weights='imagenet')

# Predictions and decoding
predictions = model.predict(img_array, verbose=0)
decoded_predictions = decode_predictions(predictions, top=5)[0]

print("\nFOOD ANALYSIS RESULTS:")
print("="*50)
for i, (imagenet_id, class_name, score) in enumerate(decoded_predictions):
    print(f"{i+1}. {class_name.replace('_', ' ').title()}: {score:.1%}")


CALORIES = {
    'strawberry': 32, 'granny smith': 52, 'golden delicious': 52, 'apple': 52,
    'banana': 89, 'orange': 47, 'lemon': 29, 'pear': 57, 'ice lolly': 150,
    'pizza': 266, 'hamburger': 254, 'hotdog': 290, 'chicken': 239, 'bread': 265,
    'cake': 371, 'ice cream': 207, 'pasta': 131, 'rice': 130, 'salad': 15
}


top_class_id = decoded_predictions[0][0]  
top_class_name = decoded_predictions[0][1].lower().replace('_', ' ')
calories = CALORIES.get(top_class_name, 200)

print(f"\nTOP DETECTION: **{top_class_name.title()}**")
print(f" ESTIMATED: **{calories} kcal** per 100g serving")
print(f"Ready for dietary tracking!")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

# Image
ax1.imshow(img)
ax1.set_title(f"Detected: {top_class_name.title()}\n{calories} kcal/100g", fontsize=12)
ax1.axis('off')

# Bar chart
top_names = [pred[1].replace('_', ' ') for pred in decoded_predictions]
top_scores = [pred[2] for pred in decoded_predictions]
ax2.barh(top_names, top_scores)
ax2.set_title("Top 5 Predictions")
ax2.set_xlabel("Confidence")


