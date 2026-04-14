from flask import Flask, render_template, request, redirect, url_for
import numpy as np
import rasterio
import io, base64
import matplotlib.pyplot as plt

app = Flask(__name__)

# -------------------------------
# FSSI AND SAD CALCULATION
# -------------------------------
def calculate_fssi_sad(red_band, green_band, blue_band):
    r = red_band.astype(float)
    g = green_band.astype(float)
    b = blue_band.astype(float)

    fssi = g / (r + 1e-6)
    fssi = np.clip(fssi, 0, 2)

    norm_rgb = np.sqrt(r**2 + g**2 + b**2) + 1e-6
    unit_g = g / norm_rgb
    sad = np.arccos(np.clip(unit_g, -1, 1))
    sad = np.degrees(sad)

    return fssi, sad

# -------------------------------
# PIXEL CLASSIFICATION
# -------------------------------
def classify_pixels(red_band, green_band, blue_band):
    r = red_band.astype(float)
    g = green_band.astype(float)
    b = blue_band.astype(float)

    inanimate_mask = (b > 180) & (b > r*1.2) & (b > g*1.2) & ((r+g+b) > 50)
    unhealthy_mask = (r > 100) & (g < 140) & (~inanimate_mask)
    moderately_unhealthy_mask = (r >= 80) & (r <= 160) & (g >= 130) & (g <= 200) & (~inanimate_mask) & (~unhealthy_mask)
    healthy_mask = (g > 150) & (r < 120) & (~inanimate_mask) & (~unhealthy_mask) & (~moderately_unhealthy_mask)

    counts = {
        "Inanimate": int(np.sum(inanimate_mask)),
        "Unhealthy": int(np.sum(unhealthy_mask)),
        "Moderately Unhealthy": int(np.sum(moderately_unhealthy_mask)),
        "Healthy": int(np.sum(healthy_mask))
    }

    return counts, unhealthy_mask, moderately_unhealthy_mask, healthy_mask, inanimate_mask

# -------------------------------
# STRESS + SEVERITY
# -------------------------------
def compute_stress_severity(unhealthy_mask, moderately_unhealthy_mask, healthy_mask):
    total_valid = np.sum(unhealthy_mask | moderately_unhealthy_mask | healthy_mask)
    if total_valid == 0:
        return 0.0, 0.0, (0.0, 0.0, 0.0)
    unhealthy_ratio = np.sum(unhealthy_mask) / total_valid
    moderately_unhealthy_ratio = np.sum(moderately_unhealthy_mask) / total_valid
    healthy_ratio = np.sum(healthy_mask) / total_valid

    stress_percent = (unhealthy_ratio + moderately_unhealthy_ratio) * 100
    severity = 1.0 * unhealthy_ratio + 0.5 * moderately_unhealthy_ratio

    return stress_percent, severity, (unhealthy_ratio, moderately_unhealthy_ratio, healthy_ratio)

# -------------------------------
# GLOBAL NDVI STORAGE
# -------------------------------
ndvi_array_global = None
red_global = None
green_global = None
blue_global = None

# -------------------------------
# ROUTES
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    global ndvi_array_global, red_global, green_global, blue_global
    if request.method == "POST":
        orthomosaic_file = request.files.get("orthomosaic")

        with rasterio.open(orthomosaic_file) as src:
            red_band = src.read(3).astype(float)
            green_band = src.read(2).astype(float)
            blue_band = src.read(1).astype(float)

        # Simple NDVI proxy: (G - R)/(G + R)
        ndvi_array = (green_band - red_band) / (green_band + red_band + 1e-6)
        ndvi_array_global = ndvi_array.tolist()
        red_global = red_band.tolist()
        green_global = green_band.tolist()
        blue_global = blue_band.tolist()

        return render_template("index.html", ndvi_array=ndvi_array_global)

    return render_template("index.html", ndvi_array=None)

@app.route("/analyze", methods=["POST"])
def analyze():
    global red_global, green_global, blue_global

    if red_global is None:
        return redirect(url_for("index"))

    red_band = np.array(red_global)
    green_band = np.array(green_global)
    blue_band = np.array(blue_global)

    fssi, sad = calculate_fssi_sad(red_band, green_band, blue_band)
    counts, unhealthy_mask, moderately_unhealthy_mask, healthy_mask, inanimate_mask = classify_pixels(red_band, green_band, blue_band)
    stress_percent, severity_index, ratios = compute_stress_severity(unhealthy_mask, moderately_unhealthy_mask, healthy_mask)

    yield_prediction = "Pending (ML model integration required)"

    # Pie chart
    labels = ["Healthy", "Stressed"]
    sizes = [100 - stress_percent, stress_percent]
    colors = ["#33a02c", "#e31a1c"]
    plt.figure(figsize=(4, 4))
    plt.pie(sizes, labels=labels, colors=colors,
            autopct="%1.1f%%", startangle=140)
    buf2 = io.BytesIO()
    plt.savefig(buf2, format="png", bbox_inches='tight')
    buf2.seek(0)
    stress_b64 = base64.b64encode(buf2.read()).decode('utf-8')
    plt.close()

    # FSSI/SAD Distribution
    unhealthy_ratio, moderately_unhealthy_ratio, healthy_ratio = ratios
    zone_values = [unhealthy_ratio, moderately_unhealthy_ratio, healthy_ratio]
    zones = ["Unhealthy", "Moderately Unhealthy", "Healthy"]
    zone_colors = ["#e31a1c", "#b2df8a", "#33a02c"]
    plt.figure(figsize=(6, 4))
    plt.bar(zones, np.array(zone_values) * 100, color=zone_colors)
    plt.xticks(rotation=15)
    plt.ylabel("Percent of Pixels (Excl. Inanimate)")
    plt.title("FSSI/SAD Distribution")
    buf4 = io.BytesIO()
    plt.savefig(buf4, format="png", bbox_inches='tight')
    buf4.seek(0)
    zones_b64 = base64.b64encode(buf4.read()).decode('utf-8')
    plt.close()

    # Severity Index
    severity_values = [unhealthy_ratio * 100, moderately_unhealthy_ratio * 50]
    severity_labels = ["Unhealthy", "Moderately Unhealthy"]
    severity_colors = ["#e31a1c", "#b2df8a"]
    plt.figure(figsize=(6, 4))
    plt.bar(severity_labels, severity_values, color=severity_colors)
    plt.ylabel("Weighted Severity (%)")
    plt.title("Severity Index")
    buf5 = io.BytesIO()
    plt.savefig(buf5, format="png", bbox_inches='tight')
    buf5.seek(0)
    severity_b64 = base64.b64encode(buf5.read()).decode('utf-8')
    plt.close()

    return render_template(
        "dashboard.html",
        stress_img=stress_b64,
        zones_img=zones_b64,
        severity_img=severity_b64,
        stress_percent=round(stress_percent, 2),
        severity_index=round(severity_index, 3),
        yield_prediction=yield_prediction,
        pixel_counts=counts
    )

if __name__ == "__main__":
    app.run(debug=True)
