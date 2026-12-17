"""Notification destinations shared by monitoring modules."""
import requests
from telegram_bot import telegram_call, TelegramError, telegram_http
from watch_notifications import deliver_watch_notification


class NotificationChannels:
    def __init__(self, registry, bot):
        self.registry = registry
        self.bot = bot
        self.handlers = {'telegram': self.telegram, 'watch': self.watch}

    def targets(self):
        settings = self.bot.settings()
        return {'telegram': settings['allowed_users'], 'watches': [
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
            else:
                raise ValueError('Choose an allowed recipient or a saved watch.')
            item = {'channel': channel, 'recipient': recipient}
            if item not in result:
                result.append(item)
        return result

    def send(self, destinations, text, image=None):
        results = []
        for target in destinations:
            try:
                self.handlers[target['channel']](target['recipient'], text, image)
                status = 'sent'
            except (ValueError, RuntimeError, OSError, KeyError, TelegramError):
                status = 'failed or unavailable'
            results.append({**target, 'status': status})
        return results

    def telegram(self, recipient, text, image):
        settings = self.bot.settings()
        if not settings['enabled'] or recipient not in settings['allowed_users']:
            raise ValueError('Telegram recipient is unavailable.')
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

    def watch(self, recipient, text, image):
        watch = self.registry.get('watch', recipient)
        if not watch:
            raise ValueError('Watch was removed.')
        deliver_watch_notification(watch, text)
