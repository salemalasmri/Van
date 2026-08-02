# Ez Heatmap

تطبيق Streamlit مبسط ومستقل يعرض:

- **Premium Heatmap** → يعتمد على `Volume × سعر الخيار (mid)`
- **Exposure Heatmap** → لليونانيات (GEX, DEX, Vanna, Charm, Speed, Vomma, Color) ويعتمد على **Open Interest** (أو Volume)

## التشغيل

```bash
cd ez_heatmap_app
python -m venv venv
source venv/bin/activate          # Linux / Mac
# أو على Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## المميزات

- اختيار الرمز (Ticker)
- اختيار تواريخ الانتهاء
- تبديل بين Premium و Exposure
- اختيار نوع الـ Greek
- اختيار Metric (OI أو Volume)
- عرض Calls / Puts / Net
- خط السعر الحالي على الخريطة

## ملاحظات

- البيانات من Yahoo Finance عبر `yfinance`
- حساب الـ Greeks بـ Black-Scholes مبسط (r = 5%)
- مناسب للتحليل السريع وليس بديلاً كاملاً عن EzOptions الأصلي
