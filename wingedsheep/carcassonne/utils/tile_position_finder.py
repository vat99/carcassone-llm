from wingedsheep.carcassonne.carcassonne_game_state import CarcassonneGameState
from wingedsheep.carcassonne.objects.coordinate import Coordinate
from wingedsheep.carcassonne.objects.playing_position import PlayingPosition
from wingedsheep.carcassonne.objects.tile import Tile
from wingedsheep.carcassonne.utils.tile_fitter import TileFitter


class TilePositionFinder:

    @staticmethod
    def possible_playing_positions(game_state: CarcassonneGameState, tile_to_play: Tile) -> [PlayingPosition]:
        if game_state.empty_board():
            return [PlayingPosition(coordinate=game_state.starting_position, turns=0)]

        playing_positions = []

        # Only empty cells adjacent to at least one placed tile can ever fit
        # (TileFitter.fits returns False when all four neighbours are None), so
        # restricting the scan to this frontier is behaviour preserving and turns
        # a full board scan into a scan over a handful of candidate cells.
        candidate_cells = TilePositionFinder._frontier_cells(game_state)

        # The rotated geometry of the tile only depends on the number of turns,
        # so compute the four rotations once instead of once per candidate cell.
        rotated_tiles = [tile_to_play.turn(tile_turns) for tile_turns in range(0, 4)]

        for row_index, column_index in candidate_cells:
            top = game_state.get_tile(row_index - 1, column_index)
            bottom = game_state.get_tile(row_index + 1, column_index)
            left = game_state.get_tile(row_index, column_index - 1)
            right = game_state.get_tile(row_index, column_index + 1)

            for tile_turns in range(0, 4):
                if TileFitter.fits(rotated_tiles[tile_turns], top=top, bottom=bottom, left=left, right=right,
                                   game_state=game_state):
                    playing_positions.append(
                        PlayingPosition(coordinate=Coordinate(row=row_index, column=column_index), turns=tile_turns))

        return playing_positions

    @staticmethod
    def _frontier_cells(game_state: CarcassonneGameState):
        """Empty board cells orthogonally adjacent to at least one placed tile."""
        rows = len(game_state.board)
        columns = len(game_state.board[0])
        candidates = set()
        for row_index in range(rows):
            board_row = game_state.board[row_index]
            if not any(board_row):
                continue
            for column_index in range(columns):
                if board_row[column_index] is None:
                    continue
                # This cell is occupied; its empty orthogonal neighbours are candidates.
                for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    n_row = row_index + d_row
                    n_col = column_index + d_col
                    if 0 <= n_row < rows and 0 <= n_col < columns and game_state.board[n_row][n_col] is None:
                        candidates.add((n_row, n_col))
        return sorted(candidates)
