import torch, cv2, sklearn, transformers, tldextract
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported())
print("opencv", cv2.__version__, "| wechat_qrcode:", hasattr(cv2, "wechat_qrcode_WeChatQRCode"))
print("sklearn", sklearn.__version__, "| transformers", transformers.__version__)
try:
    import zxingcpp; print("zxing-cpp OK")
except ImportError:
    print("zxing-cpp YOK")
print(tldextract.TLDExtract(suffix_list_urls=())("http://a.b.example.co.uk/x"))
