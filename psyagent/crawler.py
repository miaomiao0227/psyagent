"""Public HTTPS fetch with DNS pinning, redirect checks and response-size bounds."""
from __future__ import annotations
import http.client
import ipaddress
import json
import socket
import ssl
from urllib.parse import urlsplit,urljoin


def public_address(url):
    parts=urlsplit(url)
    if parts.scheme!='https' or not parts.hostname or parts.username or parts.password or parts.port not in (None,443):
        raise ValueError('only public HTTPS URLs without credentials, on port 443, are accepted')
    answers=socket.getaddrinfo(parts.hostname,443,type=socket.SOCK_STREAM)
    addresses=list(dict.fromkeys(a[4][0] for a in answers))
    if not addresses or any(not ipaddress.ip_address(a).is_global for a in addresses):
        raise ValueError('private/reserved destination blocked')
    return parts,addresses[0]


class PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self,host,address): super().__init__(host,timeout=20,context=ssl.create_default_context()); self.address=address
    def connect(self):
        raw=socket.create_connection((self.address,443),timeout=self.timeout)
        self.sock=self._context.wrap_socket(raw,server_hostname=self.host)


def fetch_public(url):
    for _ in range(5):
        parts,address=public_address(url)
        path=parts.path or '/'
        if parts.query: path+='?'+parts.query
        conn=PinnedHTTPS(parts.hostname,address)
        try:
            conn.request('GET',path,headers={'User-Agent':'PsyAgent-Research/1.0','Accept':'text/html','Accept-Encoding':'identity'})
            response=conn.getresponse()
            if response.status in (301,302,303,307,308):
                location=response.getheader('Location')
                if not location: raise ValueError('redirect missing location')
                url=urljoin(url,location); continue
            if response.status!=200: raise RuntimeError('public source HTTP '+str(response.status))
            if 'text/html' not in response.getheader('Content-Type','').lower(): raise ValueError('source is not HTML')
            body=response.read(2*1024*1024+1)
            if len(body)>2*1024*1024: raise ValueError('source exceeds HTML byte limit')
            return url,body
        finally: conn.close()
    raise ValueError('redirect limit reached')


def collect(url,topic):
    import trafilatura
    final_url,body=fetch_public(url)
    extracted=trafilatura.extract(body,url=final_url,output_format='json',with_metadata=True,
        include_comments=False,include_tables=False)
    if not extracted: raise ValueError('no article body extracted')
    parsed=json.loads(extracted)
    content=parsed.get('text','').strip()
    if not content: raise ValueError('empty extracted article')
    publication=parsed.get('date')
    if publication: publication=publication[:10]
    return {'topic':topic,'title':parsed.get('title') or final_url,'url':final_url,'content':content,
        'published_at':publication,'publisher':parsed.get('sitename') or urlsplit(final_url).hostname,
        'capture_method':'live public HTTPS fetch + trafilatura body extraction','evidence_kind':'public_web_article'}
