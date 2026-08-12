from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import requests
import io
import base64
from PIL import Image

app = Flask(__name__)

model = joblib.load('fertilizer_model.pkl')
soil_encoder = joblib.load('label_encoder_soil.pkl')
crop_encoder = joblib.load('label_encoder_crop.pkl')

price_df = pd.read_csv('fertilizer_prices.csv')
schedule_df = pd.read_csv('scheduler_data.csv')
schedule_df.columns = schedule_df.columns.str.strip()
schedule_df['Crop'] = schedule_df['Crop'].str.strip()

API_KEY = 'dfa956dfd80ff14e235f9781e95eb9ac'

CROP_DATA = {
    'Paddy':       {'yield': 18,  'market_price': 2183, 'season': 'Kharif'},
    'Wheat':       {'yield': 16,  'market_price': 2275, 'season': 'Rabi'},
    'Maize':       {'yield': 20,  'market_price': 1962, 'season': 'Kharif'},
    'Sugarcane':   {'yield': 300, 'market_price': 315,  'season': 'Annual'},
    'Cotton':      {'yield': 8,   'market_price': 6620, 'season': 'Kharif'},
    'Pulses':      {'yield': 7,   'market_price': 5440, 'season': 'Rabi'},
    'Tobacco':     {'yield': 12,  'market_price': 5000, 'season': 'Rabi'},
    'Barley':      {'yield': 14,  'market_price': 1635, 'season': 'Rabi'},
    'Millets':     {'yield': 10,  'market_price': 2500, 'season': 'Kharif'},
    'Groundnut':   {'yield': 12,  'market_price': 5550, 'season': 'Kharif'},
    'Soybean':     {'yield': 10,  'market_price': 4300, 'season': 'Kharif'},
    'Ground Nuts': {'yield': 12,  'market_price': 5550, 'season': 'Kharif'},
    'Oil seeds':   {'yield': 8,   'market_price': 5000, 'season': 'Rabi'},
}

LEAF_COLOR_TO_N = {
    'deep_green':   70,
    'light_green':  45,
    'yellow_green': 25,
    'yellow':       12,
    'purple_tinge': 55,
}
GROWTH_TO_K = {
    'strong_tall': 65,
    'normal':      45,
    'slow_weak':   22,
    'wilting':     12,
    'leaf_burn':   18,
}
LAST_FERT_TO_P = {
    'dap_superphosphate': 60,
    'npk_balanced':       45,
    'urea_only':          18,
    'nothing_year':       10,
    'organic_compost':    30,
}
SOIL_FEEL_TO_MOISTURE = {
    'dusty_cracks':  15,
    'dry_crumbles':  28,
    'moist_ball':    48,
    'wet_sticky':    65,
    'waterlogged':   80,
}

LEAF_LABELS   = {'deep_green':'Deep Green','light_green':'Light Green','yellow_green':'Yellow-Green','yellow':'Yellow','purple_tinge':'Purple Tinge'}
GROWTH_LABELS = {'strong_tall':'Strong & Tall','normal':'Normal','slow_weak':'Slow / Weak','wilting':'Wilting','leaf_burn':'Leaf Tip Burn'}
FERT_LABELS   = {'dap_superphosphate':'DAP / Superphosphate','npk_balanced':'Balanced NPK','urea_only':'Urea Only','nothing_year':'No Fertilizer (1+ yr)','organic_compost':'Organic / Compost'}
FEEL_LABELS   = {'dusty_cracks':'Dusty & Cracked','dry_crumbles':'Dry, Crumbles','moist_ball':'Moist, Forms Ball','wet_sticky':'Wet & Sticky','waterlogged':'Waterlogged'}

@app.route('/')
def home():
    return render_template('index.html',
        crops=sorted(CROP_DATA.keys()),
        price_data=price_df.to_dict(orient='records'))

@app.route('/predict', methods=['POST'])
def predict():
    city       = request.form['city'].strip()
    budget     = int(request.form.get('budget', 5000))
    land_acres = float(request.form.get('land_acres', 1))
    soil_type  = request.form['soil_type'].strip()
    crop_type  = request.form['crop_type'].strip()
    leaf_color = request.form.get('leaf_color', 'light_green')
    growth_obs = request.form.get('growth_obs', 'normal')
    last_fert  = request.form.get('last_fert', 'npk_balanced')
    soil_feel  = request.form.get('soil_feel', 'moist_ball')

    nitrogen    = LEAF_COLOR_TO_N.get(leaf_color, 35)
    potassium   = GROWTH_TO_K.get(growth_obs, 40)
    phosphorous = LAST_FERT_TO_P.get(last_fert, 30)
    moisture    = SOIL_FEEL_TO_MOISTURE.get(soil_feel, 40)

    weather_message   = 'Weather data unavailable'
    weather_temp      = '--'
    weather_condition = ''
    temperature       = 28
    humidity          = 55

    try:
        url  = f'https://api.openweathermap.org/data/2.5/weather?q={city},IN&appid={API_KEY}&units=metric'
        resp = requests.get(url, timeout=5)
        data = resp.json()
        if 'main' in data:
            temperature       = data['main']['temp']
            humidity          = data['main']['humidity']
            weather_temp      = round(temperature, 1)
            weather_condition = data['weather'][0]['main']
            weather_desc      = data['weather'][0]['description'].capitalize()
            if 'Rain' in weather_condition:
                weather_message = f'{weather_desc}. Avoid fertilizer today — rain will wash it away.'
            elif temperature > 38:
                weather_message = f'Very hot ({weather_temp}°C). Apply fertilizer in the evening.'
            else:
                weather_message = f'{weather_desc}. Good conditions for fertilizer application.'
        else:
            weather_message = f'City "{city}" not found. Check spelling.'
    except Exception as e:
        print('Weather error:', e)

    soil_encoded = soil_encoder.transform([soil_type])[0]
    crop_encoded = crop_encoder.transform([crop_type])[0]
    X = np.array([[temperature, humidity, moisture, soil_encoded, crop_encoded, nitrogen, potassium, phosphorous]])
    prediction = model.predict(X)[0]

    if leaf_color in ('yellow', 'yellow_green'):
        prediction = 'Urea'
    elif last_fert == 'urea_only':
        prediction = 'DAP'
    elif growth_obs in ('wilting', 'leaf_burn'):
        prediction = 'Potash'
    elif leaf_color == 'deep_green' and phosphorous > 50:
        prediction = '10-26-26'

    fert_row    = price_df[price_df['Fertilizer'].str.strip() == prediction]
    price       = 'Not Available'
    cheapest    = price_df.sort_values('Price').iloc[0]
    alternative = cheapest['Fertilizer']
    alt_price   = cheapest['Price']
    budget_ok   = False

    if not fert_row.empty:
        price      = fert_row.iloc[0]['Price']
        total_cost = price * land_acres
        if budget >= total_cost:
            alternative = 'Budget Sufficient'
            alt_price   = '-'
            budget_ok   = True

    score = 0
    if nitrogen >= 50:    n_status = 'Good';   score += 30
    elif nitrogen >= 30:  n_status = 'Medium'; score += 20
    else:                 n_status = 'Low';    score += 10

    if potassium >= 50:   k_status = 'Good';   score += 30
    elif potassium >= 30: k_status = 'Medium'; score += 20
    else:                 k_status = 'Low';    score += 10

    if phosphorous >= 50:  p_status = 'Good';   score += 30
    elif phosphorous >= 30:p_status = 'Medium'; score += 20
    else:                  p_status = 'Low';    score += 10

    crop_schedule = schedule_df[schedule_df['Crop'].str.strip() == crop_type]
    schedule      = crop_schedule.to_dict(orient='records')

    crop_info       = CROP_DATA.get(crop_type, {'yield': 12, 'market_price': 3000, 'season': 'Unknown'})
    estimated_yield = round(crop_info['yield'] * land_acres, 1)
    gross_revenue   = int(estimated_yield * crop_info['market_price'])
    fert_cost_num   = price if price != 'Not Available' else 1000
    total_fert_cost = int(fert_cost_num * land_acres)
    misc_cost       = int(land_acres * 8000)
    total_cost_all  = total_fert_cost + misc_cost
    net_profit      = gross_revenue - total_cost_all
    roi             = round((net_profit / total_cost_all) * 100, 1) if total_cost_all > 0 else 0

    return render_template('index.html',
        prediction=prediction, nitrogen=nitrogen, phosphorous=phosphorous, potassium=potassium,
        crop_type=crop_type, soil_type=soil_type, city=city, humidity=humidity, temperature=weather_temp,
        price=price, alternative=alternative, alt_price=alt_price, budget_ok=budget_ok,
        soil_score=score, n_status=n_status, p_status=p_status, k_status=k_status,
        weather_message=weather_message, weather_condition=weather_condition,
        schedule=schedule, land_acres=land_acres, budget=budget,
        leaf_label=LEAF_LABELS.get(leaf_color, leaf_color),
        growth_label=GROWTH_LABELS.get(growth_obs, growth_obs),
        fert_label=FERT_LABELS.get(last_fert, last_fert),
        feel_label=FEEL_LABELS.get(soil_feel, soil_feel),
        estimated_yield=estimated_yield, gross_revenue=gross_revenue,
        total_fert_cost=total_fert_cost, misc_cost=misc_cost,
        total_cost_all=total_cost_all, net_profit=net_profit, roi=roi,
        market_price_crop=crop_info['market_price'], season=crop_info['season'],
        crops=sorted(CROP_DATA.keys()),
        price_data=price_df.to_dict(orient='records'),
    )

@app.route('/api/prices')
def api_prices():
    return jsonify(price_df.to_dict(orient='records'))

# ── Leaf Image Analysis ──────────────────────────────────────────────────────

def analyze_leaf_image(pil_img):
    """
    Analyze a leaf image and return the detected leaf_color key
    matching the existing LEAF_COLOR_TO_N mapping.
    Steps:
      1. Crop center 60% to avoid background noise.
      2. Mask pixels that are likely leaf (green/yellow dominant).
      3. Compute average H, S, V of masked pixels.
      4. Map HSV ranges to one of the 5 leaf color categories.
    """
    img = pil_img.convert('RGB').resize((200, 200))
    arr = np.array(img, dtype=np.float32)

    # Crop center 60%
    h, w = arr.shape[:2]
    cy, cx = h // 2, w // 2
    r = int(min(h, w) * 0.30)
    crop = arr[cy - r: cy + r, cx - r: cx + r]

    R, G, B = crop[:,:,0], crop[:,:,1], crop[:,:,2]

    # Keep pixels where green or yellow dominates (leaf pixels)
    leaf_mask = (G > 40) & ((G > R * 0.7) | ((R > 120) & (G > 100) & (B < 80)))
    if leaf_mask.sum() < 50:          # fallback: use all pixels
        leaf_mask = np.ones(G.shape, dtype=bool)

    r_m = R[leaf_mask].mean()
    g_m = G[leaf_mask].mean()
    b_m = B[leaf_mask].mean()

    # Convert mean RGB → HSV (0-1 scale)
    rn, gn, bn = r_m / 255.0, g_m / 255.0, b_m / 255.0
    cmax = max(rn, gn, bn)
    cmin = min(rn, gn, bn)
    delta = cmax - cmin

    # Hue (0-360)
    if delta == 0:
        hue = 0
    elif cmax == rn:
        hue = 60 * (((gn - bn) / delta) % 6)
    elif cmax == gn:
        hue = 60 * (((bn - rn) / delta) + 2)
    else:
        hue = 60 * (((rn - gn) / delta) + 4)

    saturation = 0 if cmax == 0 else delta / cmax
    value      = cmax

    # ── Classify ──────────────────────────────────────────────────────────────
    # deep_green:   very green, high saturation, darker
    # light_green:  green, moderate saturation
    # yellow_green: hue shifting toward yellow, lower sat
    # yellow:       hue clearly in yellow range, low green dominance
    # purple_tinge: blue/purple component visible

    # Purple tinge: blue is relatively strong
    if bn > 0.35 and bn > gn * 0.75:
        leaf_color = 'purple_tinge'
    # Yellow: hue 40-70, red and green both high, blue low
    elif 35 <= hue <= 70 and rn > 0.40 and gn > 0.35 and bn < 0.30:
        leaf_color = 'yellow'
    # Yellow-green: hue 65-100, moderate saturation
    elif 65 <= hue <= 110 and saturation < 0.55:
        leaf_color = 'yellow_green'
    # Deep green: hue 90-160, high saturation, darker value
    elif 90 <= hue <= 160 and saturation >= 0.40 and value < 0.65:
        leaf_color = 'deep_green'
    # Light green: hue 80-160, lower saturation or brighter
    elif 75 <= hue <= 160:
        leaf_color = 'light_green'
    # Fallback: if reddish/brownish treat as yellow-green (stressed)
    else:
        leaf_color = 'yellow_green'

    confidence_map = {
        'deep_green':   'High Nitrogen — Leaf is dark green',
        'light_green':  'Moderate Nitrogen — Leaf is light green',
        'yellow_green': 'Low Nitrogen — Leaf showing yellowing',
        'yellow':       'Very Low Nitrogen — Leaf is yellow',
        'purple_tinge': 'Phosphorus Issue — Purple/reddish tinge detected',
    }
    return leaf_color, confidence_map[leaf_color], (int(r_m), int(g_m), int(b_m))


@app.route('/analyze_leaf', methods=['POST'])
def analyze_leaf():
    """
    Accepts a leaf image upload, analyzes it, and returns JSON with:
      - leaf_color  : key for the form (e.g. 'yellow_green')
      - label       : human-readable label
      - description : what it means
      - avg_color   : detected average RGB as hex
      - preview_b64 : resized image as base64 PNG for display
    """
    if 'leaf_image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['leaf_image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    allowed = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in allowed:
        return jsonify({'error': 'Unsupported file type. Use JPG, PNG, or WEBP.'}), 400

    try:
        img = Image.open(io.BytesIO(file.read()))
        leaf_color, description, avg_rgb = analyze_leaf_image(img)

        # Create small preview (150px wide)
        preview = img.copy()
        preview.thumbnail((150, 150))
        buf = io.BytesIO()
        preview.save(buf, format='PNG')
        preview_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        hex_color = '#{:02X}{:02X}{:02X}'.format(*avg_rgb)

        return jsonify({
            'leaf_color':   leaf_color,
            'label':        LEAF_LABELS.get(leaf_color, leaf_color),
            'description':  description,
            'avg_color':    hex_color,
            'preview_b64':  preview_b64,
        })
    except Exception as e:
        return jsonify({'error': f'Image processing failed: {str(e)}'}), 500

import webbrowser

if __name__ == '__main__':
    webbrowser.open(" http://127.0.0.1:5000")
    app.run(debug=True)