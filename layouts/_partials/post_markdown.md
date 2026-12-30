# {{ .Title }}

{{ if not .Date.IsZero }}- Date: {{ .Date.Format "2006-01-02" }}
{{ end }}- URL: {{ .Permalink }}
{{- with .Params.tags }}
- Tags: {{ delimit . ", " }}
{{- end }}

{{ $base := strings.TrimSuffix "/" site.BaseURL -}}
{{ $body := .RawContent -}}
{{ $body = replaceRE `(\.\./)+assets/` (printf "%s/assets/" $base) $body -}}
{{ $body = replaceRE `(src=["'])/assets/` (printf "${1}%s/assets/" $base) $body -}}
{{ $body = replaceRE `(\]\()/(assets|posts)/` (printf "${1}%s/${2}/" $base) $body -}}
{{ strings.TrimSpace $body }}
