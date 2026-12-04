import cv2
from PIL import Image
import pytesseract
import os

pytesseract.pytesseract.tesseract_cmd = r'E:\tesseract\tesseract.exe'

image = cv2.imread('images/scanned.png')
if image is None:
    print("❌ 图片读取失败，请检查 images/scanned.png")
    exit()

# 原图已经白底黑字，只转灰度 + 很轻降噪，不做二值、闭运算、增强
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (3, 3), 0)
cv2.imshow("clean gray", gray)

filename = "images/{}.png".format(os.getpid())
cv2.imwrite(filename, gray)

text = pytesseract.image_to_string(
    Image.open(filename),
    lang="chi_sim+eng",
    config="--psm 6 --oem 3"
)

print("\n=====识别结果=====")
print(text)

os.remove(filename)
cv2.waitKey(0)
cv2.destroyAllWindows()
