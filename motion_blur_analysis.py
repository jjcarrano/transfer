import numpy as np
import cv2
import matplotlib.pyplot as plt

# Next steps:
# 1. Handle diagonal movement, maybe use analytic equations for determining light distribution, sample it, then sum subpixels to form pixels as below.
# For analytic equations, Gaussian function convolved with rect is difference of error functions. To "spread" difference of error functions we probably just need to multiply by Gaussian function. To rotate we can substitute X and Y with u and v where u and v are found from multiplying [X, Y] with rotation matrix.

# 2. Figure out how to actually plot pixelated light patterns with different shifts in image i.e. how much shift is needed between frames. Generate frames showing RSO moving.

def create_light_pattern(kernelSize, subPixelResolution, subPixelsToMove):
    subPixelsToZap = max(abs(subPixelsToMove), 1)
    subPixelGridSize = kernelSize * subPixelResolution

    horizontalPixels = int(np.ceil(kernelSize + (subPixelsToZap-1) / subPixelResolution))
    subPixelGrid = np.zeros((kernelSize * subPixelResolution, horizontalPixels * subPixelResolution))

    ax = np.arange(-subPixelGridSize // 2 + 1., subPixelGridSize // 2 + 1.)
    xx, yy = np.meshgrid(ax, ax)
    sigma = .75 * subPixelResolution
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2. * sigma ** 2))
    kernel = kernel / np.sum(kernel)

    kernel /= subPixelsToZap
    for i in range(subPixelsToZap):
        subPixelGrid[:, i:subPixelGridSize + i] += kernel

    return subPixelGrid


def sample_light_pattern(shift, subPixelGrid, subPixelResolution):
    frontZerosBlock = np.zeros((subPixelGrid.shape[0], shift))
    backZerosBlock = np.zeros((subPixelGrid.shape[0], subPixelResolution - shift))
    padded = np.hstack((frontZerosBlock, subPixelGrid, backZerosBlock))
    horizontalPixels = padded.shape[1] // 101
    verticalPixels = padded.shape[0] // 101
    reshaped = padded.reshape(verticalPixels, subPixelResolution, horizontalPixels, subPixelResolution)
    downsampled = reshaped.mean(axis=(1, 3))
    return downsampled


def main():
    kernelSize = 7 # must be odd
    subPixelResolution = 101 # must be odd
    subPixelsToMove = -1*(101*3+10)

    subPixelGrid = create_light_pattern(kernelSize, subPixelResolution, subPixelsToMove)

    # plt.figure(1)
    # plt.imshow(subPixelGrid, cmap='viridis', interpolation='nearest', vmin=0 , vmax=2.7736874138787217e-05)
    # plt.show()

    # plt.figure(2)
    # plt.plot(subPixelGrid[subPixelGridSize//2, :])
    # plt.show()

    nFrames = 8
    initialSubpixelPosition = 4560
    for i in range(nFrames):
        frame = np.zeros((kernelSize, 160))
        currentSubpixelPosition = initialSubpixelPosition + subPixelsToMove * i
        pixelShift = currentSubpixelPosition // subPixelResolution
        pixelGridShift = currentSubpixelPosition % subPixelResolution
        downsampled = sample_light_pattern(pixelGridShift, subPixelGrid, subPixelResolution)
        frame[:downsampled.shape[0], pixelShift:downsampled.shape[1]+pixelShift] = downsampled

        frameToSave = np.round((frame / 2.7736874138787217e-05) * 255).astype('uint8')
        scale = 10
        frameToSave = np.repeat(np.repeat(frameToSave, scale, axis=0), scale, axis=1)
        cv2.imwrite(f'frame{i}.png', frameToSave)

        # plt.figure(3)
        # plt.imshow(downsampled, cmap='viridis', interpolation='nearest', vmin=0 , vmax=2.7736874138787217e-05)
        # plt.show()

    # horizontalZerosBlock = np.zeros((subPixelGrid.shape[0], subPixelResolution // 2 + 1))
    # padded = np.hstack((horizontalZerosBlock, subPixelGrid, horizontalZerosBlock))
    # verticalZerosBlock = np.zeros((subPixelResolution // 2 + 1, padded.shape[1]))
    # padded = np.vstack((verticalZerosBlock, padded, verticalZerosBlock))
    # blurred = cv2.blur(padded, (subPixelResolution, subPixelResolution), borderType=cv2.BORDER_CONSTANT)
    # plt.figure(4)
    # plt.imshow(blurred, cmap='viridis', interpolation='nearest', vmin=0 , vmax=2.7736874138787217e-05)
    # plt.show()

    # subPixelGrid = np.round((subPixelGrid/0.005266580877456183)*255).astype('uint8')
    # cv2.imwrite('mb1.png', subPixelGrid)


main()