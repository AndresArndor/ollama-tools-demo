"""Notification destinations shared by monitoring modules."""
import json
import requests
from telegram_bot import telegram_call, TelegramError, telegram_http, split_reply
from watch_notifications import deliver_watch_notification


class NotificationChannels:
    def __init__(self, registry, bot, pages=None):
        self.pages = pages
        self.registry = registry
        self.bot = bot
        self.handlers = {'telegram': self.telegram, 'watch': self.watch, 'pager': self.pager}

    def targets(self):
        settings, contacts = self.bot.notification_targets()
        return {'pagers': [{key: p[key] for key in ('id', 'name', 'enabled')} for p in self.registry.list('pager')],
                'telegram': [contact['id'] for contact in contacts], 'telegram_contacts': contacts,
                'telegram_enabled': settings['enabled'], 'watches': [
            {'id': watch['id'], 'name': watch['name']} for watch in self.registry.list('watch')]}

    def validate(self, destinations):
        if not isinstance(destinations, list) or len(destinations) > 100:
            raise ValueError('Choose notification recipients.')
        targets = self.targets()
        result = []
        for target in destinations:
            if not isinstance(target, dict):
                raise ValueError('Invalid notification recipient.')
            channel, recipient = target.get('channel'), target.get('recipient')
            if channel == 'telegram' and type(recipient) is int and recipient in targets['telegram']:
                pass
            elif channel == 'watch' and recipient in [watch['id'] for watch in targets['watches']]:
                pass
            elif channel == 'pager' and recipient in [pager['id'] for pager in targets['pagers']]:
                pass
            else:
                raise ValueError('Choose an allowed recipient or a saved watch or pager.')
            item = {'channel': channel, 'recipient': recipient}
            if item not in result:
                result.append(item)
        return result

    def send(self, destinations, text, image=None, *, video=None, camera_name=None):
        results = []
        for target in destinations:
            try:
                handler = self.handlers[target['channel']]
                if target['channel'] == 'pager':
                    results.append({**target, **handler(target['recipient'], camera_name)})
                    continue
                status = (handler(target['recipient'], text, image, video=video) if video
                          else handler(target['recipient'], text, image)) or 'sent'
            except Exception:  # Isolate each destination, including driver and registry failures.
                status = 'failed or unavailable'
            results.append({**target, 'status': status})
        return results

    def pager(self, recipient, camera_name):
        # Never pass analysis, media, credentials or prompts to the RF adapter.
        label = 'CAMERA ALERT'
        if camera_name:
            label += ' - ' + camera_name
        return self.pages.enqueue(recipient, label)

    def telegram(self, recipient, text, image, video=None):
        settings, contacts = self.bot.notification_targets()
        if not settings['enabled'] or type(recipient) is not int or not any(
                contact['id'] == recipient for contact in contacts):
            raise ValueError('Telegram recipient is unavailable.')
        if image and video:
            caption = text.encode('utf-16-le', errors='replace')[:2048].decode('utf-16-le', errors='ignore')
            media = [
                {'type': 'photo', 'media': 'attach://photo', 'caption': caption},
                {'type': 'video', 'media': 'attach://video', 'supports_streaming': True},
            ]
            try:
                response = telegram_http().post(
                    f"https://api.telegram.org/bot{settings['token']}/sendMediaGroup",
                    data={'chat_id': recipient, 'media': json.dumps(media, ensure_ascii=False)},
                    files={'photo': ('camera.jpg', image, 'image/jpeg'),
                           'video': ('camera.mp4', video, 'video/mp4')},
                    timeout=(4, 120), allow_redirects=False)
                if response.ok and response.json().get('ok'):
                    try:
                        for part in split_reply(text[len(caption):]):
                            current, eligible = self.bot.notification_targets()
                            if (not current['enabled'] or current['token'] != settings['token']
                                    or not any(contact['id'] == recipient for contact in eligible)):
                                return 'media sent; description incomplete'
                            telegram_call(settings['token'], 'sendMessage', chat_id=recipient, text=part)
                    except TelegramError:
                        return 'media sent; description incomplete'
                    return
                # A definite invalid-media response means the album was rejected.
                # Preserve the image alert if Telegram cannot accept the video.
                if response.status_code == 400:
                    self.telegram(recipient, text, image)
                    return 'photo sent; video failed'
            except (requests.RequestException, ValueError):
                pass
            raise RuntimeError('Telegram could not deliver the photo and video.')
        if image:
            try:
                response = telegram_http().post(
                    f"https://api.telegram.org/bot{settings['token']}/sendPhoto",
                    data={'chat_id': recipient, 'caption': text[:1024]},
                    files={'photo': ('camera.jpg', image, 'image/jpeg')},
                    timeout=(4, 25), allow_redirects=False)
                if response.ok and response.json().get('ok'):
                    return
            except (requests.RequestException, ValueError):
                pass
            raise RuntimeError('Telegram could not deliver photo.')
        telegram_call(settings['token'], 'sendMessage', chat_id=recipient, text=text[:4096])

    def watch(self, recipient, text, image, video=None):
        watch = self.registry.get('watch', recipient)
        if not watch:
            raise ValueError('Watch was removed.')
        deliver_watch_notification(watch, text)
