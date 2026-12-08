function Link(link)
  local name, anchor = link.target:match("^([%w_]+)%.md(#?.*)$")
  if name and (name == "README" or name:match("^%d%d_")) then
    link.target = name .. ".pdf" .. anchor
  end
  return link
end
