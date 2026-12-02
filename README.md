## Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework

### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

### PROBLEM STATEMENT:

To develop an image captioning system that automatically generates meaningful textual descriptions for uploaded images using the BLIP (Bootstrapping Language-Image Pre-training) model. The application provides a simple user interface using Gradio, allowing users to upload images and view the generated captions.

### DESIGN STEPS:
STEP 1: Install and Import Libraries

- Install the required libraries such as Transformers, Torch, Pillow, and Gradio.
- Import the necessary Python modules.
- Load the pre-trained BLIP image-captioning model and processor.

STEP 2: Develop Image Captioning Function

- Define a function to accept an uploaded image.
- Convert the image into RGB format.
- Process the image using the BLIP processor.
- Generate a caption using the BLIP model.
- Decode the generated output into readable text.

STEP 3: Create Gradio Interface

- Create a Gradio interface with an image upload component.
- Connect the image-captioning function to the interface.
- Display the generated caption as text.
- Launch the application and test it with different images.


### PROGRAM:
```
# Install required libraries
!pip install transformers torch gradio pillow

# Import libraries
import torch
import gradio as gr
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# Load BLIP model and processor
processor = BlipProcessor.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)

# Define image captioning function
def generate_caption(image):

    if image is None:
        return "Please upload an image"

    image = image.convert("RGB")

    inputs = processor(image, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(**inputs)

    caption = processor.decode(
        output[0],
        skip_special_tokens=True
    )

    return caption

# Create Gradio interface
demo = gr.Interface(
    fn=generate_caption,
    inputs=gr.Image(type="pil", label="Upload an Image"),
    outputs=gr.Textbox(label="Generated Caption"),
    title="Image Captioning Using BLIP",
    description="Upload an image to generate its description."
)

# Launch application
demo.launch(share=True)
```

### OUTPUT:

<img width="1443" height="1037" alt="Screenshot 2026-12-02 101855" src="https://github.com/user-attachments/assets/c8e19d3f-6675-4abb-a7a2-ab395416c2b7" />

<img width="1218" height="867" alt="Screenshot 2026-12-02 102844" src="https://github.com/user-attachments/assets/742b3928-5df6-4f70-a55b-d7cd7ed97bfe" />




### RESULT:
Thus, the image captioning prototype was successfully developed using the BLIP pre-trained model and Gradio framework. The application accepts user-uploaded images and automatically generates meaningful textual descriptions.
