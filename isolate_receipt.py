import cv2
import numpy as np


def isolate_receipt(image_path: str):
    # Load image
    img = cv2.imread(image_path)
    orig = img.copy()

    # Resize for faster processing
    scale = 1000 / img.shape[1]
    img = cv2.resize(img, None, fx=scale, fy=scale)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Smooth noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold to isolate bright paper
    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        31, 15
    )

    # Morphological closing to solidify the receipt shape
    kernel = np.ones((7, 7), np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    # Find contours
    cnts, _ = cv2.findContours(
        closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not cnts:
        return None

    # Select the largest bright object → usually the receipt
    cnt = max(cnts, key=cv2.contourArea)

    # Create mask
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [cnt], -1, 255, -1)

    # Extract receipt area only
    receipt_only = cv2.bitwise_and(img, img, mask=mask)

    # Bounding box crop (not 4-point warp)
    x, y, w, h = cv2.boundingRect(cnt)
    crop = receipt_only[y:y+h, x:x+w]

    # Return cropped + mask + intermediate if needed
    return {
        "crop": crop,
        "mask": mask,
        "binary": closed,
        "rescaled": img,
        "scale": scale
    }
