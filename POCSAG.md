# Set up local POCSAG paging

One Pi-Star station can page several alphanumeric receivers. The app connects
over SSH and uses the Pi's local MQTT broker to ask MMDVM-Host to transmit.
This path needs no DAPNET account. Leave network paging services off if you
only want local traffic.

**Check permission before enabling RF.** Consult your national radio authority,
licence conditions and band plan for frequency, power, identification, message
content and unattended operation. See also [ITU Radio Regulations, Article 25](https://search.itu.int/history/HistoryDigitalCollectionDocLibrary/1.49.48.en.101.pdf#page=334).
An example frequency or address grants no permission to use it.

**Anyone in range may read these broadcasts.** Use a public camera name and
a harmless test message. Keep personal information, credentials and private
locations out of both. A RIC selects receivers and provides no confidentiality.
One-way paging can miss alerts. Never rely on it for life safety.

## Prepare the station

1. Connect an antenna suitable for the operating band to the MMDVM board.
   Use a Raspberry Pi with Pi-Star, a board with POCSAG-capable firmware and a
   compatible alphanumeric pager covering the same band.
2. In Pi-Star, configure the modem and station callsign. Enable **POCSAG** in
   MMDVM-Host, set the permitted paging frequency and apply the configuration.
   Check the POCSAG frequency specifically. The main voice frequency can differ.
   Record the value in MHz. The app checks the configured frequency, and has no
   way to measure the transmitted signal or change the radio settings.
3. Enable SSH key access. The Pi needs a readable running MMDVM-Host configuration,
   a local MQTT broker and `mosquitto_rr`. The app expects the host's
   [modem command](https://github.com/g4klx/MMDVM-Host/blob/master/RemoteControl.cpp)
   to return JSON with an open modem and POCSAG in its modes. The SSH account
   needs access to this information and the local broker. Keep MQTT local.
4. On the Linux app server install the OpenSSH client utilities, including
   `ssh-keygen` and `ssh-keyscan`. Open the app at its **localhost** address
   and sign in if configured. LAN and forwarded requests cannot manage pagers
   or send manual tests, including when they have a valid app token.

## Pair the transmitter

1. Open **More → Settings → Notifications → Pagers (POCSAG)**. Under **Dedicated SSH key**,
   select **Generate key**. Copy the entire public line beginning with
   `ssh-ed25519`. Generating again keeps the existing key.
2. In **Pi-Star → Admin → Security → SSH → Add Key**, paste the public line for
   the account the app will use. Save it. The app stores its private key in
   `~/.local/share/ollama-pager/` under the service user's home. Protect that
   directory and remove the public key from Pi-Star when retiring the server.
3. In **Edit transmitter**, enter a label, host or IPv4 address, SSH port,
   username, callsign and expected MHz. Select **Verify host key**. Compare the
   SHA256 fingerprint with the Pi's Ed25519 host fingerprint from its console
   or another trusted source. This identifies the Pi. The dedicated app key
   identifies the client. On OpenSSH servers a console command is
   `ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub`. Dropbear installations
   may instead use `dropbearkey -y -f /etc/dropbear/dropbear_ed25519_host_key`.
   Paths vary. Cancel if uncertain. Save the transmitter to pin a verified key.
4. Select **Check connection**. This works even with transmission disabled.
   Check the modem description, POCSAG availability, frequency and any error.
   The check queries the modem and never sends a page. Enable the transmitter
   when ready. A fresh check runs before every page.

## Find and register a receiver

Look for **RIC**, **CapCode**, **Address** or **ID** in the receiver's
programming screen. Copy an **enabled** address, including any leading zeros
when comparing displays. The application stores the numeric value. A serial
number, a slot number and the A/B/C/D function setting are separate fields.

Some [GP2009N-style units](https://www.passion-radio.com/digital/gp2009n-622.html)
enter programming when you hold **Up** and **Read/Play** for about three
seconds. Use the owner's programming code if prompted. **Down** advances
through fields to the RIC slots and then the baud, polarity and frequency
screen. Photograph the original settings before editing. Firmware, button
labels and enabled-slot indicators vary. Some [versions require programming
software and a cable](https://www.witopgr.com/product/alpha-pager/). Check
the exact model's manual before changing anything.

Set the receiver to the station's POCSAG frequency, **1200 baud** and
**alphanumeric** reception where selectable. Check polarity and the function
mapping for text with your manual. A numeric-only receiver cannot display
these pages. Save and exit programming, then check the slot is still enabled.

Choose **+ Add pager**, enter a name and RIC, enable it and save. Repeat for
each distinct address. Two devices listening to the same RIC can both hear a
single transmission. Use distinct enabled RICs for independent selection.

## Send and verify one test

Edit **Test message**, select **Send test page**, check the destination and
frequency, then confirm the public transmission. Compare the receipt, Pi-Star's
**Recent Activity** and the text on the physical receiver.

| Receipt | Meaning |
| --- | --- |
| Queued | Waiting for the background worker. Up to 16 pages can wait. |
| Accepted | MMDVM-Host returned OK. Only the person checking the receiver can verify reception. |
| Failed | The queue was full, a check failed or the host rejected the request. |
| Unconfirmed | The connection or service stopped without a definitive reply. Check the pager before deciding whether to send again. |

There is no automatic retry. The worker serializes commands. It checks the
station callsign, modem, mode and configured frequency over a pinned SSH
session, then sends `page <RIC> <message>` using
[mosquitto_rr](https://mosquitto.org/man/mosquitto_rr-1.html) on
`host/command` and `host/response`.

## Choose automatic alerts

- On localhost, open **More → Settings → Notifications → Camera alerts**.
  Expand a camera, choose receivers under **Pagers** and select **Save recipients**.
  Use **Edit notification rules** to change conditions and cooldowns.
  Enabled monitoring rules send the callsign
  and a short label such as `N0CALL CAMERA ALERT - Entry`. Camera test analyses
  and retests are silent. Photos, video, prompts and analysis remain off RF.
- In **Notifications → Pagers (POCSAG)**, select **Edit** for a receiver,
  enable completion notifications and choose a **Completion message**. **Notification only** is the default and keeps
  the short status alert. **Reply text (truncated)** sends the final answer
  from web chats and Telegram, or the last speaker's answer in a completed
  dialogue. Each reply fits one page. Long replies end with `...` after ASCII
  conversion, within the 160-character limit including the callsign.
- **Reply text is public for all users of this server and bot.** Anyone in RF
  range can read it. The app uses only the visible answer field. It falls back
  to a status alert for empty or unreadable text, apparent reasoning tags and
  some common credential patterns. These checks cannot reliably identify all
  sensitive information. Keep **Notification only** for private conversations.
- Disable a receiver to pause its alerts or disable the transmitter to pause
  all paging. Deleting a receiver removes its camera selections. Other channels
  retain their own settings and delivery results.

## Troubleshooting

- **SSH fails** — Check hostname resolution, port, username, key registration
  and service user. Keep private key permissions at 0600. If the Pi was
  reinstalled, verify its new host fingerprint independently before saving.
- **No modem or POCSAG unavailable** — Check the running host, firmware support,
  POCSAG enablement and MQTT utility. Older builds may lack the modem query.
  Verify the process exposes its absolute configuration path and the account
  can read it. The app blocks sending when it cannot verify the station.
- **Frequency or callsign mismatch** — Compare the saved expectations with
  Pi-Star, correct the appropriate setting and apply changes there. Recheck.
- **Accepted, no alert** — Look for activity at the station. Check coverage,
  antenna, battery, band, frequency, enabled RIC, polarity and silent mode.
- **Unreadable text** — Check 1200 baud and the alphanumeric function. Try
  plain English first. Output is printable ASCII, with Cyrillic transliterated
  where possible and a 160-character limit including the callsign.

## Optional initial import

The UI is sufficient for setup. For a fresh database you can instead run this
once as the service user from the project directory. Replace the illustrative
values with your own. Keep any local import file outside the repository.

```sh
.venv/bin/python pager_notifications.py --provision <<'JSON'
{
  "transmitter": {
    "name": "Home station", "host": "radio.example.invalid", "port": 22,
    "username": "operator", "callsign": "N0CALL", "frequency_hz": 433500000,
    "enabled": false
  },
  "pager": {
    "name": "Desk", "ric": 123456, "type": "alphanumeric",
    "enabled": true, "completion_alerts": false
  }
}
JSON
```

The importer uses the device database selected by `OLLAMA_DEVICE_DB` or the
usual local default. It skips configured installations and records a one-time
marker. Restarting or running it again leaves deleted receivers deleted.
Complete SSH pairing under **Settings → Notifications → Pagers (POCSAG)** before enabling the station. See
[OpenAPI](openapi.yaml) for the local management endpoints.
