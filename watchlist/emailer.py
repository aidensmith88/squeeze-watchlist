"""Send an HTML email through Gmail SMTP (needs a Gmail app password)."""
import os, smtplib, ssl
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


def send(subject: str, html: str, text: str = ''):
    user = os.environ['GMAIL_ADDRESS']
    pw = os.environ['GMAIL_APP_PASSWORD'].replace(' ', '')
    to = os.environ.get('EMAIL_TO') or user
    msg = MIMEMultipart('alternative')
    msg['Subject'], msg['From'], msg['To'] = subject, user, to
    msg.attach(MIMEText(text or 'Open this email in an HTML-capable client.', 'plain'))
    msg.attach(MIMEText(html, 'html'))
    with smtplib.SMTP_SSL('smtp.gmail.com', 465, context=ssl.create_default_context()) as s:
        s.login(user, pw)
        s.sendmail(user, [a.strip() for a in to.split(',')], msg.as_string())


def preview(path: str, html: str):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w') as f:
        f.write(html)


if __name__ == '__main__':
    send('Squeeze watchlist: test email', '<p>Test from the squeeze-watchlist GitHub workflow. Gmail sending works.</p>')
    print('Test email sent')
