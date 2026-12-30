"""Read-only interpretation of current and historical ICON experiment variants."""


def icon_variant(config):
    algorithm = config.get('algorithm')
    if algorithm == 'icon-c':
        algorithm = 'icon'
    mode = config.get('teacher_conditioning','reference')
    if algorithm == 'classifier-ct-nll':
        return {'reference':'icon','global':'icon-g'}.get(mode)
    if algorithm in ('icon','icon-g'):
        expected = 'global' if algorithm=='icon-g' else 'reference'
        return algorithm if mode==expected or 'teacher_conditioning' not in config else None
    return None


def deprecated_marginal(config):
    return config.get('teacher_conditioning')=='marginal'
