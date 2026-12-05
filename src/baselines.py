import numpy as np


def triad_templates():
    # 24 binary templates: major {0,4,7}, minor {0,3,7}, rotated to every root, unit length
    templates = np.zeros((24, 12))
    for root in range(12):
        for k in [0, 4, 7]:
            templates[2 * root, (root + k) % 12] = 1
        for k in [0, 3, 7]:
            templates[2 * root + 1, (root + k) % 12] = 1
    return templates / np.linalg.norm(templates, axis=1, keepdims=True)


def template_predict(mean_chroma):
    # cosine similarity between each mean-chroma row and every template; pick the largest
    mean_chroma = np.atleast_2d(mean_chroma)
    mean_chroma = mean_chroma / (np.linalg.norm(mean_chroma, axis=1, keepdims=True) + 1e-9)
    return np.argmax(mean_chroma @ triad_templates().T, axis=1)
