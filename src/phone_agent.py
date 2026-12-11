import base64
import io
import json
import re
import subprocess
import time
import xml.etree.ElementTree as ET
import requests
import uiautomator2 as u2

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
TEXT_MODEL = "qwen3:4b-instruct"
VISION_MODEL = "qwen3-vl:4b"

# సెక్యూరిటీ బ్లాక్‌లిస్ట్: నీ పర్మిషన్ లేకుండా చిట్టి వీటిని ఓపెన్ చేయదు
RESTRICTED_PACKAGES = {
    "com.phonepe.app",                        # PhonePe
    "com.google.android.apps.nbu.paisa.user", # Google Pay
    "net.one97.paytm",                        # Paytm
    "in.org.npci.upiapp",                     # BHIM UPI
    "com.miui.gallery",                       # Gallery
    "com.google.android.apps.photos",         # Google Photos
    "com.coloros.gallery3d",                  # Oppo/Realme Gallery
    "com.vivo.gallery",                       # Vivo Gallery
    "com.sec.android.gallery3d",              # Samsung Gallery
    "com.android.settings",                   # Settings
    "com.google.android.gm",                  # Gmail
    "com.android.mms",                        # SMS / OTPs
    "com.google.android.apps.messaging",      # Messages
}

APP_PACKAGES = {
    "youtube": "com.google.android.youtube",
    "spotify": "com.spotify.music",
    "zomato": "com.application.zomato",
    "swiggy": "in.swiggy.android",
    "whatsapp": "com.whatsapp",
    "chrome": "com.android.chrome",
    "maps": "com.google.android.apps.maps",
    "uber": "com.ubercab",
    "ola": "com.olacabs.customer",
}


def _discover_phone_ips() -> list[str]:
    candidates = []
    try:
        ipconfig_out = subprocess.check_output("ipconfig", text=True, stderr=subprocess.DEVNULL)
        for gw in re.findall(r"Default Gateway[.\s]*:\s*(\d+\.\d+\.\d+\.\d+)", ipconfig_out):
            if gw != "0.0.0.0" and gw not in candidates:
                candidates.append(gw)
    except Exception:
        pass

    try:
        arp_out = subprocess.check_output(["arp", "-a"], text=True, stderr=subprocess.DEVNULL)
        for ip in re.findall(r"(\d+\.\d+\.\d+\.\d+)\s+[0-9a-f-]{17}\s+dynamic", arp_out, re.I):
            if ip not in candidates and not ip.endswith(".255"):
                candidates.append(ip)
    except Exception:
        pass
    return candidates


def ensure_phone_connected() -> str | None:
    try:
        out = subprocess.check_output(["adb", "devices"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if ":5555\tdevice" in line:
                return line.split("\t")[0].strip()
    except Exception:
        return None

    for ip in _discover_phone_ips():
        target = f"{ip}:5555"
        res = subprocess.run(["adb", "connect", target], capture_output=True, text=True, timeout=3)
        if "connected" in res.stdout.lower():
            return target
    return None


def _extract_ui_elements(d: u2.Device) -> list[dict]:
    xml_str = d.dump_hierarchy(compressed=True)
    root = ET.fromstring(xml_str)
    elements = []
    idx = 0

    for node in root.iter("node"):
        text = (node.attrib.get("text") or "").strip()
        desc = (node.attrib.get("content-desc") or "").strip()
        res_id = (node.attrib.get("resource-id") or "").split("/")[-1]
        clickable = node.attrib.get("clickable") == "true"
        scrollable = node.attrib.get("scrollable") == "true"
        editable = node.attrib.get("focusable") == "true" and "EditText" in node.attrib.get("class", "")
        bounds = node.attrib.get("bounds", "")

        label = text or desc or (res_id if clickable else "")
        if label and (clickable or scrollable or editable or len(label) <= 45):
            nums = list(map(int, re.findall(r"\d+", bounds)))
            if len(nums) == 4:
                cx, cy = (nums[0] + nums[2]) // 2, (nums[1] + nums[3]) // 2
                elements.append({
                    "id": idx,
                    "label": label[:50],
                    "type": "input" if editable else ("button" if clickable else "text"),
                    "x": cx,
                    "y": cy,
                })
                idx += 1
    return elements[:45]


def _ask_vision_fallback(d: u2.Device, user_goal: str) -> dict:
    img = d.screenshot()
    w, h = img.size
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=70)
    b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

    prompt = (
        f"You control an Android screen ({w}x{h} pixels). Goal: '{user_goal}'. "
        'Reply ONLY with JSON: {"action":"tap","x":540,"y":1200} or {"action":"done","reply":"Done"}.'
    )
    resp = requests.post(
        OLLAMA_URL,
        json={
            "model": VISION_MODEL,
            "prompt": prompt,
            "images": [b64_img],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1, "num_predict": 100},
        },
        timeout=20,
    ).json()
    try:
        return json.loads(resp.get("response", "{}"))
    except Exception:
        return {"action": "done", "reply": "Could not read screen."}


def run_phone_task(user_goal: str, allow_sensitive: bool = False) -> str:
    serial = ensure_phone_connected()
    if not serial:
        return "Phone connect avvaledu. Hotspot on chesi okasari USB tho adb tcpip 5555 run cheyyi."

    d = u2.connect(serial)
    if not d.info.get("screenOn"):
        d.screen_on()

    goal_lower = user_goal.lower()
    for app_key, pkg in APP_PACKAGES.items():
        if app_key in goal_lower and d.app_current().get("package") != pkg:
            if pkg in RESTRICTED_PACKAGES and not allow_sensitive:
                return f"Security block: {app_key} restricted."
            d.app_start(pkg)
            time.sleep(2.0)
            break

    for _step in range(8):
        current_pkg = d.app_current().get("package", "")

        if current_pkg in RESTRICTED_PACKAGES and not allow_sensitive:
            d.press("home")
            return f"Security block: {current_pkg} ki access ledhu."

        elements = _extract_ui_elements(d)
        if len(elements) < 3:
            cmd = _ask_vision_fallback(d, user_goal)
        else:
            prompt = f"""You control an Android phone via UI actions.
User Goal: "{user_goal}"
Current App Package: "{current_pkg}"
Known Safe Packages: {json.dumps(APP_PACKAGES)}
Visible Screen Elements: {json.dumps(elements, ensure_ascii=False)}

Choose the SINGLE next action to achieve the goal. Reply ONLY in valid JSON:
- {{"action": "launch", "package": "com.google.android.youtube"}}
- {{"action": "tap", "x": 540, "y": 1100}}
- {{"action": "type", "text": "search query", "submit": true}}
- {{"action": "scroll_down"}}
- {{"action": "back"}}
- {{"action": "done", "reply": "Short spoken confirmation"}}
"""
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": TEXT_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.1, "num_predict": 120},
                },
                timeout=15,
            ).json()
            try:
                cmd = json.loads(resp.get("response", "{}"))
            except json.JSONDecodeError:
                continue

        act = cmd.get("action")
        if act == "launch":
            pkg = cmd.get("package", "")
            if pkg in RESTRICTED_PACKAGES and not allow_sensitive:
                return f"Security block: {pkg} restricted."
            d.app_start(pkg)
            time.sleep(2.0)
        elif act == "tap":
            d.click(int(cmd["x"]), int(cmd["y"]))
            time.sleep(1.2)
        elif act == "type":
            d.send_keys(cmd.get("text", ""), clear=True)
            if cmd.get("submit", False):
                d.press("enter")
            time.sleep(1.2)
        elif act == "scroll_down":
            d.swipe_ext("up", scale=0.75)
            time.sleep(1.0)
        elif act == "back":
            d.press("back")
            time.sleep(0.8)
        elif act == "done":
            return cmd.get("reply", "Phone lo complete chesanu.")

    return "Phone lo steps complete ayyayi, okasari screen check cheyyi."