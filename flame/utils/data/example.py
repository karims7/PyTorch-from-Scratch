class Field(object):

    def __init__(self, transform=None, dtype=None):
        self.transform = transform
        self.dtype = dtype

    def process(self, value):
        if self.transform is not None:
            value = self.transform(value)
        if self.dtype is not None:
            value = value.astype(self.dtype)
        return value

class Example(object):
    @classmethod
    def fromlist(cls, values, fields):
        example = cls()
        for (value, field) in zip(values, fields):
            assert len(field) == 2, f"expected a field template similar to \
                                    ('name_field', Field()) but got {format(field)}"
            assert isinstance(field[1], Field), f"expected a field template similar to \
                                                ('name_field', Field()) but got {format(field)}"
            name = field[0]
            value = field[1].process(value)
            setattr(example, name, value)

        return example
