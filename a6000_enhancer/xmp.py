"""Optional XMP sidecar with develop notes for Lightroom."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from a6000_enhancer.metadata import ImageMetadata


def write_lightroom_sidecar(
    path: Path,
    *,
    preset_name: str,
    metadata: ImageMetadata,
) -> None:
    iso = metadata.iso if metadata.iso else "unknown"
    camera = metadata.camera_model or "Sony a6000"
    description = (
        f"Processed with a6000-enhancer preset '{preset_name}'. "
        f"Camera: {camera}, ISO: {iso}. Import TIFF for full quality."
    )
    xmp = f"""<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:dc="http://purl.org/dc/elements/1.1/"
      xmlns:xmp="http://ns.adobe.com/xap/1.0/">
      <dc:description>
        <rdf:Alt>
          <rdf:li xml:lang="x-default">{escape(description)}</rdf:li>
        </rdf:Alt>
      </dc:description>
      <xmp:CreatorTool>a6000-enhancer</xmp:CreatorTool>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xmp, encoding="utf-8")
