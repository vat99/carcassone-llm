from wingedsheep.carcassonne.objects.coordinate_with_side import CoordinateWithSide


class City:
    def __init__(self, city_positions: [CoordinateWithSide], finished: bool):
        self.city_positions = city_positions
        self.finished = finished

    # Value equality: the same city reached from two of its edges is one city.
    # Without this a farm scores a city once per edge that touches the field.
    def __eq__(self, other):
        return isinstance(other, City) and frozenset(self.city_positions) == frozenset(other.city_positions)

    def __hash__(self):
        return hash(frozenset(self.city_positions))
