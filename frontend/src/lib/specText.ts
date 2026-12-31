export function htmlToPlain(text: string): string {
  if (!text) return "";
  let value = text.replace(/<br\s*\/?>/gi, "\n");
  value = value.replace(/<(p|div|h[1-6]|blockquote|ul|ol|table|tr)[^>]*>/gi, "\n");
  value = value.replace(/<\/(p|div|h[1-6]|blockquote|ul|ol|table|tr)>/gi, "\n\n");
  value = value.replace(/<li[^>]*>/gi, "• ");
  value = value.replace(/<[^>]+>/g, "");
  value = value
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'");
  value = value.replace(/•\s+/g, "• ");
  value = value.replace(/[ \t]+\n/g, "\n").replace(/\n{3,}/g, "\n\n");
  return value.trim();
}

export function firstParagraph(text: string, max = 280): string {
  const para = text.split(/\n{2,}/)[0]?.trim() || text.trim();
  if (para.length <= max) return para;
  return para.slice(0, max).replace(/\s+\S*$/, "") + "…";
}
