def interpret_source(source_id):
    mapping = {
        0: "Deepfakes",
        1: "Face2Face",
        2: "FaceSwap",
        3: "NeuralTextures"
    }
    return mapping.get(source_id, "Unknown")