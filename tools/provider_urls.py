"""Separate provider attribution pages from allowlisted image delivery."""

from urllib.parse import parse_qsl, urlsplit

from tools.asset_catalog import AssetError
from tools.asset_http import https_host

PAGE_HOSTS = {
    "met": {"www.metmuseum.org", "metmuseum.org"},
    "cleveland": {"www.clevelandart.org", "clevelandart.org"},
    "wikimedia_commons": {"commons.wikimedia.org"},
}
IMAGE_HOSTS = {
    "met": {"images.metmuseum.org"},
    "cleveland": {"openaccess-cdn.clevelandart.org"},
    "wikimedia_commons": {"upload.wikimedia.org", "thumb.wikimedia.org"},
    "art_institute_of_chicago": {"www.artic.edu"},
    "nasa": {"images-assets.nasa.gov"},
}
COMMONS_TRACKING = {"utm_source", "utm_campaign", "utm_content"}


class ProviderURLRejected(AssetError):
    """A provider returned an unexpected attribution or delivery URL."""


def provider_url(value: object, provider: str, field: str, *, image: bool = False) -> str:
    try:
        host = https_host(value)
    except AssetError:
        raise ProviderURLRejected(f"{provider} {field}: expected a public HTTPS URL.") from None
    hosts = IMAGE_HOSTS if image else PAGE_HOSTS
    if host not in hosts[provider]:
        raise ProviderURLRejected(f"{provider} {field}: unexpected hostname {host[:120]}.")
    parts = urlsplit(value)
    if parts.query and image and provider == "wikimedia_commons":
        parameters = parse_qsl(parts.query, keep_blank_values=True)
        if parameters and all(key in COMMONS_TRACKING for key, _ in parameters):
            parts = parts._replace(query="")
    if parts.query or parts.fragment:
        raise ProviderURLRejected(f"{provider} {field}: unexpected query or fragment on {host}.")
    return parts.geturl()
