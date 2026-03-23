# Neural Network Models

Place ONNX model files in this directory for enhanced classification performance.

## Supported Formats

- **ONNX** (.onnx) - Preferred format
- Models should be saved in ONNX opset 11 or later

## Usage

```bash
# Use a custom model for classification
./traffic-sign-recognition --model models/traffic_signs.onnx input.mp4
```

## Model Requirements

### Input Specification
- **Shape**: [1, 3, 224, 224] (batch, channels, height, width)
- **Type**: Float32
- **Range**: [0.0, 1.0] (normalized RGB)
- **Format**: CHW (Channels, Height, Width)

### Output Specification
- **Shape**: [1, num_classes] where num_classes >= 4
- **Type**: Float32
- **Classes**: [Stop, Yield, SpeedLimit, Other, ...]

### Expected Classes
0. Stop
1. Yield
2. SpeedLimit
3. Other

Additional classes beyond index 3 will be mapped to "Other".

## Performance Optimization

### CUDA Support
Models will automatically use CUDA if available for faster inference.

### Model Optimization
- Use dynamic shapes if possible
- Quantize models for embedded deployment
- Target input resolution of 224x224 for best performance

## Training Data Recommendations

- **Dataset Size**: 1000+ images per class minimum
- **Augmentation**: Rotation, scaling, brightness variation
- **Balance**: Equal representation of each sign type
- **Validation**: 20% held-out test set

## Example Model Sources

- Custom trained on GTSRB dataset
- Transfer learning from ImageNet
- MobileNet/EfficientNet architectures recommended for embedded use